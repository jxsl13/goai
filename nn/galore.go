package nn

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/tensor"
)

// GaLore (Zhao et al. 2024, arXiv:2403.03507, §R81): memory-efficient FULL-parameter
// training by Gradient Low-Rank Projection. The weights stay full-rank; only the
// gradient and the Adam optimizer state are low-rank. For a matrix parameter W[m,n]
// GaLore projects the gradient into a rank-r subspace P (the top-r singular vectors
// of G, recomputed by SVD only every Gap steps), runs Adam THERE — so the moment
// state is O(r·max(m,n)) instead of Adam's O(m·n) — then projects the normalized
// update back and applies W ← W − lr·Scale·P·Adam(PᵀG). Non-matrix parameters use
// plain Adam. This gives near-full-rank training quality at a fraction of the
// optimizer memory (the headline: pre-training LLaMA-7B on a 24 GB GPU).
type GaLore struct {
	Params []*tensor.Tensor // parameters this optimizer updates
	LR     float64          // learning rate
	Rank   int              // projection rank r (default 128, capped at the reduced dim)
	Scale  float64          // update scale α (default 0.25)
	Gap    int              // steps between SVD subspace refreshes (default 200)
	Beta1  float64          // Adam first-moment decay (default 0.9)
	Beta2  float64          // Adam second-moment decay (default 0.999)
	Eps    float64          // Adam denominator epsilon (default 1e-8)

	t  int
	st []*galoreState // per-parameter state (nil until first use)
}

// galoreState holds one parameter's projection and Adam moments.
type galoreState struct {
	proj [][]float64 // top-r singular vectors P (proj[k] is the k-th, length = reduced dim)
	left bool        // true: project rows (m≤n), R=PᵀG; false: project cols, R=GP
	m, v []float64   // Adam moments in the projected (or full, for non-matrix) space
}

// GaLoreOption configures a GaLore optimizer (functional-options idiom, §C12).
type GaLoreOption func(*GaLore)

// WithGaLoreRank sets the projection rank r — the dimension of the low-rank subspace GaLore
// keeps its Adam optimizer state in (the whole point: memory-efficient training).
//
// In plain terms: GaLore compresses the optimizer's memory by working in a small r-dimensional
// slice of each weight matrix instead of the full thing. r is that slice's size. Boundary
// behavior — small r saves the most memory but may miss update directions (underfitting the
// step); large r approaches full-rank Adam and loses the memory savings.
//
// Default 128 (research-grounded: the GaLore paper's reference rank for LLM training, §R81).
func WithGaLoreRank(r int) GaLoreOption { return func(g *GaLore) { g.Rank = r } }

// WithGaLoreScale sets the update scale α applied to the projected-back gradient.
//
// In plain terms: how strongly the low-rank update is scaled before it hits the weights — the
// analogue of a LoRA scaling factor. Boundary behavior — too small underuses the update; too
// large overshoots. Default 0.25 (research-grounded: the GaLore reference scale, §R81).
func WithGaLoreScale(a float64) GaLoreOption { return func(g *GaLore) { g.Scale = a } }

// WithGaLoreGap sets the number of steps between SVD refreshes of the low-rank subspace.
//
// In plain terms: GaLore periodically recomputes (via SVD) which low-rank slice to work in;
// this is how many steps it reuses one before refreshing. Boundary behavior — small gap keeps
// the subspace accurate but pays frequent SVD cost; large gap amortizes the SVD but lets the
// subspace go stale. Default 200 (research-grounded: the GaLore reference update gap, §R81).
func WithGaLoreGap(gap int) GaLoreOption { return func(g *GaLore) { g.Gap = gap } }

// WithGaLoreBetas sets the inner Adam's moment EMA decays β₁, β₂ (applied within the low-rank
// subspace).
//
// In plain terms: same momentum/variance smoothing as Adam, just done in GaLore's compressed
// space. Boundary behavior as in Adam. Defaults 0.9, 0.999 (research-grounded: standard Adam
// values, GaLore paper §R81).
func WithGaLoreBetas(b1, b2 float64) GaLoreOption {
	return func(g *GaLore) { g.Beta1, g.Beta2 = b1, b2 }
}

// NewGaLore builds a GaLore optimizer over params with learning rate lr and the
// paper's defaults (rank 128, scale 0.25, gap 200, Adam β 0.9/0.999).
func NewGaLore(params []*tensor.Tensor, lr float64, opts ...GaLoreOption) *GaLore {
	g := &GaLore{Params: params, LR: lr, Rank: 128, Scale: 0.25, Gap: 200, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8}
	for _, o := range opts {
		o(g)
	}
	g.st = make([]*galoreState, len(params))
	return g
}

// matAt reads a parameter/gradient tensor into a dense [rows][cols] matrix.
//
//perfscan:ignore PS3033 [][]float64 fn signature, structural not a loop win
func matAt(t *tensor.Tensor) [][]float64 {
	r, c := t.Shape()[0], t.Shape()[1]
	// The caller may mutate this matrix. Cast always creates independent
	// storage, including when the input is already FP64.
	data := t.Cast(tensor.F64).Storage().F64()
	m := make([][]float64, r)
	for i := range m {
		m[i] = data[i*c : (i+1)*c : (i+1)*c]
	}
	return m
}

// galoreProjection returns the top-r singular-vector projection of gradient G[m,n]:
// when m≤n the left vectors U[:, :r] (from the eigenvectors of GGᵀ), else the right
// vectors V[:, :r] (from GᵀG). proj[k] is the k-th vector; left reports the side.
func galoreProjection(g [][]float64, rank int) (proj [][]float64, left bool) {
	m, n := len(g), len(g[0])
	gram := galoreGram(g)
	_, vecs := linalg.SymEig(gram)
	return vecs[:min(rank, len(gram))], m <= n
}

// Both GGᵀ and GᵀG are symmetric. Pair opposite rows to balance the
// triangular workload. Each entry still sums in ascending feature order.
func galoreGram(g [][]float64) [][]float64 {
	m, n := len(g), len(g[0])
	d := min(m, n)
	data := make([]float64, d*d)
	gram := make([][]float64, d)
	for i := range gram {
		gram[i] = data[i*d : (i+1)*d : (i+1)*d]
	}
	parStepRows((d+1)/2, d*d*max(m, n), func(lo, hi int) {
		for a := lo; a < hi; a++ {
			for side, i := range [2]int{a, d - 1 - a} {
				if side == 1 && i == a {
					break
				}
				row := gram[i]
				if m <= n {
					x := g[i]
					for j := i; j < d; j++ {
						y := g[j][:n]
						var sum float64
						for k, v := range x {
							sum += v * y[k]
						}
						row[j] = sum
					}
				} else {
					for _, x := range g {
						v := x[i]
						for j := i; j < d; j++ {
							row[j] += v * x[j]
						}
					}
				}
				for j := i + 1; j < d; j++ {
					gram[j][i] = row[j]
				}
			}
		}
	})
	return gram
}

// project maps the full gradient G into the low-rank subspace: R = PᵀG (left) or
// R = GP (right). Returned flat row-major with the reduced shape.
//
//perfscan:ignore PS3033 [][]float64 fn signature, structural
func galoreProjectDown(g, proj [][]float64, left bool) []float64 {
	r := len(proj)
	m, n := len(g), len(g[0])
	if left { // R[a][j] = Σ_i P[a][i] G[i][j]  → [r,n]
		// ikj/axpy: the dot form accumulated each output through one scalar, a serial
		// FMADD chain running at the FMA's latency rather than its throughput (PS4008).
		// BIT-IDENTICAL — each output still sums over i in ascending order from +0, and
		// out is freshly allocated, so it is already zeroed for the += form.
		out := make([]float64, r*n)
		//perfscan:ignore PS3046 already ikj/axpy optimized projectDown
		for i := range m {
			gi := g[i]
			//perfscan:ignore PS3040 already-optimal axpy inner
			for a := range r {
				//perfscan:ignore PS3016 already-optimal projectDown loop
				av := proj[a][i]
				oa := out[a*n : a*n+n]
				for j := range oa {
					oa[j] += av * gi[j]
				}
			}
		}
		return out
	}
	// R[i][a] = Σ_j G[i][j] P[a][j]  → [m,r]
	out := make([]float64, m*r)
	//perfscan:ignore PS3034 out alloc, resource-only
	for i := range m {
		gi := g[i]
		//perfscan:ignore PS6010 PS4008-declined dot (alloc), already evaluated
		for a := range r {
			var s float64
			pa := proj[a][:n]
			// Declined for ALLOCATION, not for speed. Muon's matmulABt is the same
			// A·Bᵀ shape with both operands contiguous in the summation index, and the
			// ikj rewrite won 2.09x there — contiguity is NOT the reason to decline.
			// What rules it out here is that the ikj form needs a transposed copy of
			// proj, an n×r allocation on every call, against a projection whose other
			// three arms allocate nothing.
			//perfscan:ignore PS4008 declined on allocation, not speed — see above
			for j := range pa {
				s += gi[j] * pa[j]
			}
			out[i*r+a] = s
		}
	}
	return out
}

// galoreProjectUp maps a reduced-space update back to full [m,n]: N = P·R (left) or
// N = R·Pᵀ (right).
//
//perfscan:ignore PS3033 [][]float64 fn signature, structural
func galoreProjectUp(red []float64, proj [][]float64, left bool, m, n int) [][]float64 {
	r := len(proj)
	out := make([][]float64, m)
	for i := range m {
		//perfscan:ignore PS2008,PS3064 alloc, resource-only
		out[i] = make([]float64, n)
	}
	// Both branches run ikj/axpy for the reason given on galoreProjectDown, and are
	// bit-identical for the same one: the sum over a stays ascending, and out's rows
	// are freshly allocated (hence zero) so accumulating into them is safe.
	if left { // N[i][j] = Σ_a P[a][i] R[a][j]
		for a := range r {
			pa, ra := proj[a], red[a*n:a*n+n]
			for i := range m {
				av := pa[i]
				oi := out[i][:n]
				for j := range oi {
					oi[j] += av * ra[j]
				}
			}
		}
		return out
	}
	// N[i][j] = Σ_a R[i][a] P[a][j]
	//perfscan:ignore PS3043 already ikj/axpy optimized projectUp
	for i := range m {
		oi := out[i][:n]
		//perfscan:ignore PS1007 already-optimal projectUp axpy inner
		for a := range r {
			av := red[i*r+a]
			pa := proj[a][:n]
			for j := range oi {
				//perfscan:ignore PS3075 already-optimal ikj projectUp
				oi[j] += av * pa[j]
			}
		}
	}
	return out
}

// Step applies one GaLore update. Parameters with a nil gradient are skipped.
func (g *GaLore) Step(grad GradFn) error {
	g.t++
	b1c := 1 - math.Pow(g.Beta1, float64(g.t))
	b2c := 1 - math.Pow(g.Beta2, float64(g.t))
	// GradFn is the caller's and is not documented thread-safe, so gather every gradient SERIALLY
	// first; the per-parameter projection/Adam/update below touches only that parameter's own
	// galoreState slot, its own p, and private scratch, so it fans out
	// bit-identically, since each parameter's
	// arithmetic is untouched and only which goroutine runs it moves. The expensive refresh-step
	// eigendecomposition (galoreProjection→SymEig) then runs concurrently across parameters.
	grads := make([]*tensor.Tensor, len(g.Params))
	work := 0
	for pi, p := range g.Params {
		gt := grad(p)
		if gt == nil {
			continue
		}
		if !gt.Shape().Equal(p.Shape()) {
			return fmt.Errorf("nn: GaLore grad shape %v != param %v", gt.Shape(), p.Shape())
		}
		grads[pi] = gt
		work += p.Numel()
	}
	parallelRows(len(g.Params), max(work/max(len(g.Params), 1), 1), func(plo, phi int) {
		for pi := plo; pi < phi; pi++ {
			if grads[pi] != nil {
				g.stepParam(pi, g.Params[pi], grads[pi], b1c, b2c)
			}
		}
	})
	return nil
}

// stepParam applies the GaLore update to one parameter (own state/scratch, so the loop above bands).
func (g *GaLore) stepParam(pi int, p, gt *tensor.Tensor, b1c, b2c float64) {
	st := g.st[pi]
	// Non-matrix parameters: plain Adam on the full gradient (paper applies the projection only to 2-D).
	if p.Ndim() != 2 {
		if st == nil {
			st = &galoreState{m: make([]float64, p.Numel()), v: make([]float64, p.Numel())}
			g.st[pi] = st
		}
		//perfscan:ignore PS1001,PS5001 non-2D Adam bias path, low numel + Unravel | (1-beta) invariant, resource-only; low-numel path
		for i := range p.Numel() {
			idx := tensor.Unravel(i, p.Shape())
			gv := gt.AtF64(idx...)
			st.m[i] = g.Beta1*st.m[i] + (1-g.Beta1)*gv
			st.v[i] = g.Beta2*st.v[i] + (1-g.Beta2)*gv*gv
			upd := (st.m[i] / b1c) / (math.Sqrt(st.v[i]/b2c) + g.Eps)
			p.SetF64(p.AtF64(idx...)-g.LR*upd, idx...)
		}
		return
	}
	var mat [][]float64
	if st == nil || (g.Gap > 0 && g.t%g.Gap == 0) {
		mat = matAt(gt)
	}
	rows, cols := p.Shape()[0], p.Shape()[1]
	if st == nil {
		proj, left := galoreProjection(mat, g.Rank)
		r := len(proj)
		red := r * cols
		if !left {
			red = rows * r
		}
		st = &galoreState{proj: proj, left: left, m: make([]float64, red), v: make([]float64, red)}
		g.st[pi] = st
	} else if g.Gap > 0 && g.t%g.Gap == 0 {
		st.proj, st.left = galoreProjection(mat, g.Rank) // refresh subspace; keep moments
	}
	// project → Adam in subspace → project back.
	red := galoreReduce(gt, mat, st.proj, st.left)
	defer galoreReduced.put(red)
	galoreAdam(red, st.m, st.v, g.Beta1, g.Beta2, b1c, b2c, g.Eps)
	galoreApply(p, nil, red, st.proj, st.left, g.LR*g.Scale)
}

// Replace each projected gradient with its Adam update after both moments
// consume it. Explicit rounding fixes the same products as in the serial
// loop before the compiler contracts the other terms on ARM64.
func galoreAdam(red, m, v []float64, beta1, beta2, b1c, b2c, eps float64) {
	parStep(len(red), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x := red[i]
			m[i] = float64(beta1*m[i]) + (1-beta1)*x
			v[i] = beta2*v[i] + float64((1-beta2)*x*x)
			red[i] = (m[i] / b1c) / (math.Sqrt(v[i]/b2c) + eps)
		}
	})
}
