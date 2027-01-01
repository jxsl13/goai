package nn

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// Optimizers (§T17). Step reads gradients through a lookup function — pass
// tape.Grad directly (the method value fits) — and updates parameters in place.
// Optimizer state (momentum/moments) is kept in float64 regardless of parameter
// dtype: the master-state analog of §V10, so f32 training does not lose update
// precision to state rounding. AdamF32 is the explicit incumbent-precision
// exception for accelerator parity and reduced state bandwidth.

// GradFn maps a parameter tensor to its gradient (nil = no gradient this step).
type GradFn func(*tensor.Tensor) *tensor.Tensor

// flatF64 returns the flat row-major []float64 view of t when t is F64 and
// contiguous (any base offset), else nil — the precondition for the typed
// optimizer fast paths below (§base-perf: dtype-switch once, no per-element
// Unravel/AtF64/SetF64 dispatch).
func flatF64(t *tensor.Tensor) []float64 {
	if t.Dtype() != tensor.F64 || !t.IsContiguous() {
		return nil
	}
	off := t.Offset()
	return t.Storage().F64()[off : off+t.Numel()]
}

// flatF32 is flatF64 for F32 tensors.
func flatF32(t *tensor.Tensor) []float32 {
	if t.Dtype() != tensor.F32 || !t.IsContiguous() {
		return nil
	}
	off := t.Offset()
	return t.Storage().F32()[off : off+t.Numel()]
}

// WrapFloat32 can create distinct storage objects over overlapping slices.
// Compare the full backing ranges so strided weight views are covered too.
func optimizerStorageOverlaps(p, g *tensor.Tensor) bool {
	if p.Storage() == g.Storage() {
		return true
	}
	if p.Dtype() != tensor.F32 || g.Dtype() != tensor.F32 {
		return false
	}
	return strided.OverlapF32(p.Storage().F32(), g.Storage().F32())
}

// Optimizer updates its parameters from gradients.
type Optimizer interface {
	Step(grad GradFn) error
}

// --- SGD ---

// SGD is stochastic gradient descent, optionally with classical momentum in the
// torch formulation: v ← μ·v + g; p ← p − lr·v.
type SGD struct {
	Params []*tensor.Tensor // parameters this optimizer updates
	// LR is the learning rate (step size). In plain terms: how far to step downhill each
	// update. Boundary behavior: LR→0 stalls learning; too large diverges. SGD is more
	// LR-sensitive than Adam (no per-coordinate scaling) — must be tuned per task; common
	// vision starting points are 0.1 with momentum, far smaller without.
	LR float64
	// Momentum is the classical momentum coefficient μ. In plain terms: how much of the
	// previous step's direction to carry forward, which smooths noise and accelerates down
	// long valleys. Boundary behavior: 0 = plain SGD (no inertia); →1 overshoots and can
	// oscillate. SPECIAL VALUE: 0 = disabled (no velocity buffer allocated). Typical 0.9.
	Momentum float64
	vel      [][]float64
}

// NewSGD builds an SGD optimizer over params. momentum 0 gives plain SGD; 0.9 is the
// standard momentum value (Sutskever et al. 2013) and a good default when in doubt.
func NewSGD(params []*tensor.Tensor, lr, momentum float64) *SGD {
	s := &SGD{Params: params, LR: lr, Momentum: momentum}
	if momentum != 0 {
		s.vel = make([][]float64, len(params))
		for i, p := range params {
			s.vel[i] = make([]float64, p.Numel())
		}
	}
	return s
}

// Step applies one update. Parameters with nil gradient are skipped.
func (s *SGD) Step(grad GradFn) error {
	//perfscan:ignore PS3044 param-map small memory-bound fraction; grad closure unsafe
	for pi, p := range s.Params {
		g := grad(p)
		if g == nil {
			continue
		}
		if !g.Shape().Equal(p.Shape()) {
			return fmt.Errorf("nn: SGD grad shape %v != param %v", g.Shape(), p.Shape())
		}
		var vel []float64
		if s.Momentum != 0 {
			vel = s.vel[pi]
		}
		vectorOK := p.Storage() != g.Storage() && sgdVectorEligible(p.Numel(), vel != nil)
		// Typed fast paths (contiguous f64/f32 pairs): flat loops with the update
		// arithmetic in float64 exactly as the generic path computes it.
		if pf := flatF64(p); pf != nil {
			if gf := flatF64(g); gf != nil {
				// Per-element (vel[i],pf[i] each written once) ⇒ chunking is bit-identical; large
				// DRAM-resident params fan across cores, small ones stay inline. See parStep.
				parStep(len(gf), func(lo, hi int) {
					if vectorOK {
						lo += sgdF64VectorPrefix(pf, gf, vel, lo, hi, s.LR, s.Momentum)
					}
					for i := lo; i < hi; i++ {
						gv := gf[i]
						if vel != nil {
							vel[i] = s.Momentum*vel[i] + gv
							gv = vel[i]
						}
						pf[i] -= s.LR * gv
					}
				})
				continue
			}
		} else if pf := flatF32(p); pf != nil {
			if gf := flatF32(g); gf != nil {
				parStep(len(gf), func(lo, hi int) {
					if vectorOK {
						lo += sgdF32VectorPrefix(pf, gf, vel, lo, hi, s.LR, s.Momentum)
					}
					for i := lo; i < hi; i++ {
						gv := float64(gf[i])
						if vel != nil {
							vel[i] = s.Momentum*vel[i] + gv
							gv = vel[i]
						}
						pf[i] = float32(float64(pf[i]) - s.LR*gv)
					}
				})
				continue
			}
		}
		if (mixedUpdate{sgd: s, m: vel}).run(p, g) {
			continue
		}
		// Generic fallback: any dtype/layout via the widening accessors.
		for i := range p.Numel() {
			idx := tensor.Unravel(i, p.Shape())
			gv := g.AtF64(idx...)
			if vel != nil {
				vel[i] = s.Momentum*vel[i] + gv
				gv = vel[i]
			}
			p.SetF64(p.AtF64(idx...)-s.LR*gv, idx...)
		}
	}
	return nil
}

// --- Adam ---

// Adam implements Kingma & Ba (2015), "Adam: A Method for Stochastic
// Optimization", with bias correction and eps added outside the square root
// (the paper's and torch's formulation):
//
//	m ← β₁m + (1−β₁)g;  v ← β₂v + (1−β₂)g²
//	m̂ = m/(1−β₁ᵗ);  v̂ = v/(1−β₂ᵗ);  p ← p − lr·m̂/(√v̂ + ε)
type Adam struct {
	Params []*tensor.Tensor // parameters this optimizer updates

	// LR is the learning rate (step size). In plain terms: how big a step to take
	// downhill each update — too small and training crawls, too large and it diverges
	// (loss to NaN). Boundary behavior: as LR→0 no learning happens; past the stability
	// threshold (problem-specific) the loss oscillates or explodes. No universal default
	// (it is the one hyperparameter you must tune) — 1e-3 is the classic Adam starting
	// point (Kingma & Ba 2015 §6.1), 1e-4–3e-4 typical for transformer pretraining.
	LR float64
	// Beta1 is the first-moment (momentum) EMA decay. In plain terms: how much the
	// optimizer smooths the gradient direction over recent steps — higher = smoother,
	// more inertia. Boundary behavior: 0 = no momentum (react only to the current
	// gradient); →1 = averages over a very long horizon and reacts sluggishly. Default
	// 0.9 (Kingma & Ba 2015 §6, the near-universal value).
	Beta1 float64
	// Beta2 is the second-moment (variance) EMA decay used for per-coordinate step
	// scaling. In plain terms: how much history goes into estimating each parameter's
	// gradient magnitude, which normalizes the step. Boundary behavior: too low makes
	// the variance estimate noisy (unstable steps); →1 makes it slow to adapt. Default
	// 0.999 (Kingma & Ba 2015 §6); some LLM recipes use 0.95 for stability at scale.
	Beta2 float64
	// Eps is the denominator epsilon added outside the square root for numerical
	// stability. In plain terms: a tiny floor that stops division by (near-)zero when a
	// parameter's gradient variance is small. Boundary behavior: too small risks huge
	// steps on rarely-updated parameters; larger eps (1e-6..1e-4) caps the effective
	// step and can help stability at scale. Default 1e-8 (Kingma & Ba 2015 §6 / PyTorch; §R9).
	Eps float64
	// WeightDecay > 0 selects AdamW's decoupled decay (Loshchilov & Hutter 2019, §R26):
	// p ← p·(1−lr·wd) − lr·m̂/(√v̂+ε). In plain terms: gently shrink every
	// weight toward zero each step (regularization) — decoupled means it does not get
	// tangled into the adaptive step like classic L2. Boundary behavior: 0 = plain Adam
	// (no decay); large wd over-regularizes and underfits. SPECIAL VALUE: 0 = disabled.
	// Typical 0.01–0.1 for transformer training (0.1 is a common LLM default).
	WeightDecay float64

	m, v   [][]float64
	active [][]bool
	t      int
}

// Adam and AdamF32 track large matrices independently. Skip the
// metadata allocation entirely for small models and other platforms.
func adamActivity(params []*tensor.Tensor) [][]bool {
	if runtime.GOARCH != "arm64" {
		return nil
	}
	var active [][]bool
	for i, p := range params {
		if p.Ndim() == 2 && p.Numel() >= 1<<18 {
			if active == nil {
				active = make([][]bool, len(params))
			}
			active[i] = make([]bool, 1+(p.Numel()-1)/adamBlock)
		}
	}
	return active
}

// NewAdam builds an Adam optimizer (Kingma & Ba 2015) with the canonical, research-grounded
// defaults β₁=0.9, β₂=0.999, ε=1e-8 and no weight decay — the values the paper recommends in
// §6 and that PyTorch/TensorFlow ship. Only the learning rate lr has no universal default and
// must be chosen for the task (see the LR field doc). Override the β/ε fields directly for the
// occasional recipe that needs it (e.g. β₂=0.95 at large scale).
func NewAdam(params []*tensor.Tensor, lr float64) *Adam {
	a := &Adam{Params: params, LR: lr, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8}
	a.active = adamActivity(params)
	a.m = make([][]float64, len(params))
	a.v = make([][]float64, len(params))
	for i, p := range params {
		a.m[i] = make([]float64, p.Numel())
		a.v[i] = make([]float64, p.Numel())
	}
	return a
}

// NewAdamW builds AdamW (Loshchilov & Hutter 2019) — Adam with DECOUPLED weight decay wd, the
// standard optimizer for transformer/LLM training. In plain terms: like Adam but also shrinks
// weights toward zero each step, which generalizes better than folding decay into the gradient.
// wd is the one extra knob (see the WeightDecay field): 0 reduces to plain Adam, 0.01–0.1 is
// the usual band, 0.1 a common LLM default.
func NewAdamW(params []*tensor.Tensor, lr, wd float64) *Adam {
	a := NewAdam(params, lr)
	a.WeightDecay = wd
	return a
}

// adamF64Coefficients holds the constants loaded by the vector kernels.
type adamF64Coefficients struct {
	beta1, beta2, oneMinusBeta1, oneMinusBeta2 float64
	invCorrection1, invCorrection2, lr, eps    float64
	decay                                      float64
}

// Step applies one Adam/AdamW update. The timestep advances once per Step call.
func (a *Adam) Step(grad GradFn) error {
	a.t++
	c1 := 1 - math.Pow(a.Beta1, float64(a.t))
	c2 := 1 - math.Pow(a.Beta2, float64(a.t))
	ic1, ic2 := 1/c1, 1/c2          // bias-correction reciprocals: hoist the two invariant divides out of the per-element loop
	decay := 1 - a.LR*a.WeightDecay // 1 when wd==0 → plain Adam
	for pi, p := range a.Params {
		g := grad(p)
		if g == nil {
			continue
		}
		if !g.Shape().Equal(p.Shape()) {
			return fmt.Errorf("nn: Adam grad shape %v != param %v", g.Shape(), p.Shape())
		}
		m, v := a.m[pi], a.v[pi]
		vectorOK := p.Storage() != g.Storage()
		rates := adamF64Coefficients{
			beta1: a.Beta1, beta2: a.Beta2, oneMinusBeta1: 1 - a.Beta1, oneMinusBeta2: 1 - a.Beta2,
			invCorrection1: ic1, invCorrection2: ic2, lr: a.LR, eps: a.Eps, decay: decay,
		}
		var active []bool
		if a.active != nil && a.active[pi] != nil {
			if len(m) == p.Numel() && adamCanSkip(p, g, a.active[pi], &rates) {
				active = a.active[pi]
			} else {
				a.active[pi] = nil
			}
		}
		// Typed fast paths (contiguous f64/f32 pairs): flat loops, moments and the
		// update arithmetic in float64 exactly as the generic path computes them.
		if pf := flatF64(p); pf != nil {
			if gf := flatF64(g); gf != nil {
				// Per-element (m[i],v[i],pf[i] each written once) ⇒ chunking is bit-identical; large
				// DRAM-resident params fan across cores, small ones stay inline. See parStep.
				adamDispatch(p, g, active, decay, func(lo, hi int) {
					if vectorOK {
						lo += adamF64VectorPrefix(pf[lo:hi], gf[lo:hi], m[lo:hi], v[lo:hi], &rates)
					}
					for i := lo; i < hi; i++ {
						gv := gf[i]
						//perfscan:ignore PS3084 Adam moment update bandwidth-bound; sqrt/div dominates
						m[i] = a.Beta1*m[i] + (1-a.Beta1)*gv
						//perfscan:ignore PS3084 Adam moment update bandwidth-bound; sqrt/div dominates
						v[i] = a.Beta2*v[i] + (1-a.Beta2)*gv*gv
						mh := m[i] * ic1
						vh := v[i] * ic2
						pf[i] = pf[i]*decay - a.LR*mh/(math.Sqrt(vh)+a.Eps)
					}
				})
				continue
			}
		} else if pf := flatF32(p); pf != nil {
			if gf := flatF32(g); gf != nil {
				adamDispatch(p, g, active, decay, func(lo, hi int) {
					if vectorOK {
						lo += adamF32F64VectorPrefix(pf[lo:hi], gf[lo:hi], m[lo:hi], v[lo:hi], &rates)
					}
					for i := lo; i < hi; i++ {
						gv := float64(gf[i])
						//perfscan:ignore PS3084 Adam F32 moment update bandwidth-bound; sqrt/div dominates
						m[i] = a.Beta1*m[i] + (1-a.Beta1)*gv
						//perfscan:ignore PS3084 Adam F32 moment update bandwidth-bound; sqrt/div dominates
						v[i] = a.Beta2*v[i] + (1-a.Beta2)*gv*gv
						mh := m[i] * ic1
						vh := v[i] * ic2
						pf[i] = float32(float64(pf[i])*decay - a.LR*mh/(math.Sqrt(vh)+a.Eps))
					}
				})
				continue
			}
		}
		u := mixedUpdate{adam: &rates, m: m, v: v}
		if active != nil {
			adamDispatch(p, g, active, decay, func(lo, hi int) {
				if p.Dtype() == tensor.F64 || g.Dtype() == tensor.F64 {
					mixedRange[float64](p, g, u, lo, hi)
				} else {
					mixedRange[float32](p, g, u, lo, hi)
				}
			})
			continue
		}
		if u.run(p, g) {
			continue
		}
		// Generic fallback: any dtype/layout via the widening accessors.
		for i := range p.Numel() {
			idx := tensor.Unravel(i, p.Shape())
			gv := g.AtF64(idx...)
			//perfscan:ignore PS3084 declined-dtype generic fallback; not hot
			m[i] = a.Beta1*m[i] + (1-a.Beta1)*gv
			//perfscan:ignore PS3084 declined-dtype generic fallback; not hot
			v[i] = a.Beta2*v[i] + (1-a.Beta2)*gv*gv
			mh := m[i] * ic1
			vh := v[i] * ic2
			p.SetF64(p.AtF64(idx...)*decay-a.LR*mh/(math.Sqrt(vh)+a.Eps), idx...)
		}
	}
	return nil
}

// AdamF32 is AdamW with F32 moment state and F32 update arithmetic, matching
// the precision used by accelerator-native optimizers in major ML runtimes.
// It is deliberately distinct from Adam, whose F64 master state remains the
// higher-precision default. AdamF32 accepts only contiguous F32 parameters and
// gradients so every backend can implement the same arithmetic contract.
type AdamF32 struct {
	Params []*tensor.Tensor // contiguous F32 parameters updated by Step

	LR          float64 // learning rate applied to the adaptive update and decay
	Beta1       float64 // first-moment exponential decay in [0,1)
	Beta2       float64 // second-moment exponential decay in [0,1)
	Eps         float64 // positive denominator floor outside the square root
	WeightDecay float64 // non-negative decoupled AdamW decay coefficient

	m, v   [][]float32
	active [][]bool // blocks that have needed a full moment update
	t      int
}

// NewAdamF32 builds an F32-state Adam optimizer with canonical Adam defaults.
func NewAdamF32(params []*tensor.Tensor, lr float64) *AdamF32 {
	a := &AdamF32{Params: params, LR: lr, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8}
	a.active = adamActivity(params)
	a.m = make([][]float32, len(params))
	a.v = make([][]float32, len(params))
	for i, p := range params {
		a.m[i] = make([]float32, p.Numel())
		a.v[i] = make([]float32, p.Numel())
	}
	return a
}

// NewAdamWF32 builds an F32-state AdamW optimizer with decoupled weight decay.
func NewAdamWF32(params []*tensor.Tensor, lr, wd float64) *AdamF32 {
	a := NewAdamF32(params, lr)
	a.WeightDecay = wd
	return a
}

// adamF32Coefficients holds the constants loaded by the vector kernel.
type adamF32Coefficients struct {
	beta1, beta2, oneMinusBeta1, oneMinusBeta2 float32
	invCorrection1, invCorrection2, lr, eps    float32
	decay                                      float32
}

// Step applies one F32 Adam/AdamW update. The scalar configuration is narrowed
// once per step, then all state and arithmetic remain F32.
func (a *AdamF32) Step(grad GradFn) error {
	a.t++
	b1, b2 := float32(a.Beta1), float32(a.Beta2)
	lr, eps := float32(a.LR), float32(a.Eps)
	ic1 := float32(1) / (float32(1) - float32(math.Pow(float64(b1), float64(a.t))))
	ic2 := float32(1) / (float32(1) - float32(math.Pow(float64(b2), float64(a.t))))
	decay := float32(1) - lr*float32(a.WeightDecay)
	rates := adamF32Coefficients{
		beta1: b1, beta2: b2, oneMinusBeta1: 1 - b1, oneMinusBeta2: 1 - b2,
		invCorrection1: ic1, invCorrection2: ic2, lr: lr, eps: eps, decay: decay,
	}
	for pi, p := range a.Params {
		g := grad(p)
		if g == nil {
			continue
		}
		if !g.Shape().Equal(p.Shape()) {
			return fmt.Errorf("nn: AdamF32 grad shape %v != param %v", g.Shape(), p.Shape())
		}
		pf, gf := flatF32(p), flatF32(g)
		if pf == nil || gf == nil {
			return fmt.Errorf("nn: AdamF32 parameter %d requires contiguous F32 parameter and gradient", pi)
		}
		m, v := a.m[pi], a.v[pi]
		// A wrapped gradient can overlap a weight even with distinct
		// storage objects. Preserve scalar order for shifted views.
		overlap := strided.OverlapF32(pf, gf)
		if a.active != nil && a.active[pi] != nil {
			active := a.active[pi]
			if !overlap && len(gf) == len(m) && adamSparseCandidate(gf, active, &rates) {
				adamSparseStep(pf, gf, m, v, active, rates)
				continue
			}
			// Once a dense update runs the zero-moment proof is lost.
			a.active[pi] = nil
		}
		if overlap {
			adamF32Range(pf, gf, m, v, &rates, false)
		} else if len(gf) < parStepMinElems || runtime.GOMAXPROCS(0) == 1 {
			adamF32Range(pf, gf, m, v, &rates, true)
		} else {
			adamF32Parallel(pf, gf, m, v, rates)
		}
	}
	return nil
}

// Keep the worker closure off the serial path for small adapter matrices,
// normalization weights and biases.
func adamF32Parallel(p, g, m, v []float32, rates adamF32Coefficients) {
	parStep(len(g), func(lo, hi int) {
		adamF32Range(p[lo:hi], g[lo:hi], m[lo:hi], v[lo:hi], &rates, true)
	})
}

func adamF32Range(p, g, m, v []float32, r *adamF32Coefficients, vector bool) {
	start := 0
	if vector {
		start = adamF32VectorPrefix(p, g, m, v, r)
	}
	for i := start; i < len(g); i++ {
		gv := g[i]
		m[i] = float32(r.beta1*m[i]) + r.oneMinusBeta1*gv
		v[i] = r.beta2*v[i] + float32(r.oneMinusBeta2*gv*gv)
		mh, vh := m[i]*r.invCorrection1, v[i]*r.invCorrection2
		p[i] = p[i]*r.decay - r.lr*mh/(float32(math.Sqrt(float64(vh)))+r.eps)
	}
}

// ClipGradNorm rescales all gradients so their combined global L2 norm does not
// exceed maxNorm (the standard transformer-training stabilizer). It returns a
// GradFn wrapping grad — evaluate the global norm once, then scale each grad by
// min(1, maxNorm/norm). The reported pre-clip norm is returned too.
func ClipGradNorm(params []*tensor.Tensor, grad GradFn, maxNorm float64) (GradFn, float64) {
	var sumsq float64
	for _, p := range params {
		g := grad(p)
		if g == nil {
			continue
		}
		// Typed fast paths (contiguous f32/f64): flat accumulation in float64,
		// exactly the arithmetic of the generic widening path.
		if gf := flatF64(g); gf != nil {
			sumsq = parSumSqF64(gf, sumsq)
			continue
		}
		if gf := flatF32(g); gf != nil {
			sumsq = parSumSqF32(gf, sumsq)
			continue
		}
		// Keep the incoming sum and logical order even above the
		// parallel threshold. Reassociation can change whether we clip.
		if gf := flatHalf(g); gf != nil {
			sumsq = sumHalfSquares(gf, g.Dtype(), sumsq)
			continue
		}
		if g.Ndim() == 2 {
			switch g.Dtype() {
			case tensor.F64:
				sumsq = matrixSquares(g, g.Storage().F64(), sumsq)
			case tensor.F32:
				sumsq = matrixSquares(g, g.Storage().F32(), sumsq)
			default:
				sumsq = matrixSquares(g, g.Storage().U16(), sumsq)
			}
			continue
		}
		for i := range g.Numel() {
			v := g.AtF64(tensor.Unravel(i, g.Shape())...)
			sumsq += v * v
		}
	}
	norm := math.Sqrt(sumsq)
	scale := 1.0
	if norm > maxNorm && norm > 0 {
		scale = maxNorm / norm
	}
	if scale == 1 {
		return grad, norm
	}
	return func(p *tensor.Tensor) *tensor.Tensor {
		g := grad(p)
		if g == nil {
			return nil
		}
		out := tensor.New(g.Dtype(), g.Shape())
		// Typed fast paths: fresh `out` is contiguous, so a flat scaled copy is the
		// generic per-element loop without the Unravel/accessor overhead.
		if gf := flatF64(g); gf != nil {
			of := out.Storage().F64()
			// element-wise (of[i] written once) ⇒ chunking is bit-identical; large grads fan out.
			parStep(len(gf), func(lo, hi int) {
				scaleClippedGradients(of[lo:hi], gf[lo:hi], scale)
			})
			return out
		}
		if gf := flatF32(g); gf != nil {
			of := out.Storage().F32()
			parStep(len(gf), func(lo, hi int) {
				scaleClippedGradients(of[lo:hi], gf[lo:hi], scale)
			})
			return out
		}
		if gf := flatHalf(g); gf != nil {
			of := out.Storage().U16()
			parStep(len(gf), func(lo, hi int) {
				scaleHalfGradients(of[lo:hi], gf[lo:hi], g.Dtype(), scale)
			})
			return out
		}
		if g.Ndim() == 2 {
			switch g.Dtype() {
			case tensor.F64:
				clipMatrix(g, out.Storage().F64(), g.Storage().F64(), scale)
			case tensor.F32:
				clipMatrix(g, out.Storage().F32(), g.Storage().F32(), scale)
			default:
				clipMatrix(g, out.Storage().U16(), g.Storage().U16(), scale)
			}
			return out
		}
		for i := range g.Numel() {
			idx := tensor.Unravel(i, g.Shape())
			out.SetF64(g.AtF64(idx...)*scale, idx...)
		}
		return out
	}, norm
}

// Apply the same FP64 scale and single FP32 rounding as SetF64 before
// narrowing. The temporary stays local to the current worker.
func scaleHalfGradients(dst, src []uint16, dt tensor.Dtype, scale float64) {
	var buf [512]float32
	for off := 0; off < len(src); off += len(buf) {
		end := min(off+len(buf), len(src))
		values := buf[:end-off]
		if dt == tensor.F16 {
			half.WidenF16Words(values, src[off:end])
			scaleClippedGradients(values, values, scale)
			half.NarrowF16Words(dst[off:end], values)
		} else {
			half.WidenBF16Words(values, src[off:end])
			scaleClippedGradients(values, values, scale)
			half.NarrowBF16Words(dst[off:end], values)
		}
	}
}

func scaleClippedGradients[T float32 | float64](out, grad []T, scale float64) {
	done := scaleGradVectorPrefix(out, grad, scale)
	for i, value := range grad[done:] {
		out[done+i] = T(float64(value) * scale)
	}
}

// WarmupCosine is the standard LLM learning-rate schedule: linear warmup over
// the first `warmup` steps (from 0 to baseLR), then cosine decay to minLR over
// the remaining steps to `total`. step is 0-indexed.
func WarmupCosine(step, warmup, total int, baseLR, minLR float64) float64 {
	if step < warmup {
		if warmup == 0 {
			return baseLR
		}
		return baseLR * float64(step+1) / float64(warmup)
	}
	if step >= total {
		return minLR
	}
	progress := float64(step-warmup) / float64(total-warmup)
	return minLR + 0.5*(baseLR-minLR)*(1+math.Cos(math.Pi*progress))
}

// Lion (EvoLved Sign Momentum, Chen et al. 2023) is a memory-efficient optimizer:
// it keeps only a momentum buffer (no second moment like Adam — half the state)
// and steps by the SIGN of an interpolated momentum, so every coordinate moves by
// the same magnitude lr. Update (Alg. 2, §R65): c = β1·m + (1−β1)·g; then
// θ −= lr·(sign(c) + λ·θ); then m = β2·m + (1−β2)·g (momentum updated AFTER the
// step, with β2 ≠ β1; the weight decay λ is decoupled, AdamW-style).
type Lion struct {
	Params      []*tensor.Tensor // parameters this optimizer updates
	LR          float64          // learning rate (step size)
	Beta1       float64          // update-interpolation EMA decay (~0.9)
	Beta2       float64          // momentum EMA decay (~0.99)
	WeightDecay float64          // decoupled weight-decay coefficient (λ)

	m [][]float64
}

// LionOption configures a Lion optimizer (functional-options idiom, §C12).
type LionOption func(*Lion)

// WithLionBetas sets Lion's two EMA coefficients: β1 blends the momentum into the
// update direction, β2 decays the momentum buffer carried to the next step.
//
// In plain terms: β1 controls how much recent history steers this step; β2 how long the
// momentum remembers. Boundary behavior — both near 1 make Lion sluggish; near 0 make it
// react only to the latest gradient. Because Lion steps by the SIGN of the momentum (every
// coordinate moves ±lr regardless of gradient size), it needs a smaller lr and larger
// weight decay than Adam.
//
// Defaults 0.9, 0.99 (research-grounded): the values from Chen et al. 2023 (§R65) and the
// lion-pytorch reference; β2 > β1 is intentional (a longer memory for the stored momentum).
func WithLionBetas(beta1, beta2 float64) LionOption {
	return func(l *Lion) { l.Beta1, l.Beta2 = beta1, beta2 }
}

// WithLionWeightDecay sets Lion's decoupled weight decay λ (AdamW-style).
//
// In plain terms: shrink weights toward zero each step. Boundary behavior — 0 = no decay;
// too large underfits. Lion typically wants λ ROUGHLY 3–10× larger than Adam's because its
// sign-based update has a smaller effective step. SPECIAL VALUE: 0 = disabled.
//
// Default 0 (research-grounded): off unless set; Chen et al. 2023 (§R65) use decoupled decay
// tuned per task — a common starting point is ~10× the AdamW value you would otherwise use.
func WithLionWeightDecay(wd float64) LionOption {
	return func(l *Lion) { l.WeightDecay = wd }
}

// NewLion builds a Lion optimizer over params with learning rate lr and the
// canonical defaults β1=0.9, β2=0.99, no weight decay.
func NewLion(params []*tensor.Tensor, lr float64, opts ...LionOption) *Lion {
	l := &Lion{Params: params, LR: lr, Beta1: 0.9, Beta2: 0.99}
	for _, o := range opts {
		o(l)
	}
	l.m = make([][]float64, len(params))
	for i, p := range params {
		l.m[i] = make([]float64, p.Numel())
	}
	return l
}

// Step applies one Lion update.
func (l *Lion) Step(grad GradFn) error {
	for pi, p := range l.Params {
		g := grad(p)
		if g == nil {
			continue
		}
		if !g.Shape().Equal(p.Shape()) {
			return fmt.Errorf("nn: Lion grad shape %v != param %v", g.Shape(), p.Shape())
		}
		m := l.m[pi]
		// Typed fast paths (contiguous f64/f32 pairs): flat loops, momentum and the
		// update arithmetic in float64 exactly as the generic path computes them.
		if pf := flatF64(p); pf != nil {
			if gf := flatF64(g); gf != nil {
				// Per-element (m[i],pf[i] each written once) ⇒ chunking is bit-identical; large
				// DRAM-resident params fan across cores, small ones stay inline. See parStep.
				parStep(len(gf), func(lo, hi int) {
					for i := lo; i < hi; i++ {
						gv := gf[i]
						c := l.Beta1*m[i] + (1-l.Beta1)*gv // interpolate (β1)
						pv := pf[i]
						pf[i] = pv - l.LR*(signf(c)+l.WeightDecay*pv) // sign step + decoupled wd
						//perfscan:ignore PS3084 Lion moment update bandwidth-bound streaming; FMA numerics-only
						m[i] = l.Beta2*m[i] + (1-l.Beta2)*gv // momentum after (β2)
					}
				})
				continue
			}
		} else if pf := flatF32(p); pf != nil {
			if gf := flatF32(g); gf != nil {
				parStep(len(gf), func(lo, hi int) {
					for i := lo; i < hi; i++ {
						gv := float64(gf[i])
						c := l.Beta1*m[i] + (1-l.Beta1)*gv
						pv := float64(pf[i])
						pf[i] = float32(pv - l.LR*(signf(c)+l.WeightDecay*pv))
						//perfscan:ignore PS3084 Lion F32 moment update bandwidth-bound streaming
						m[i] = l.Beta2*m[i] + (1-l.Beta2)*gv
					}
				})
				continue
			}
		}
		if (mixedUpdate{lion: l, m: m}).run(p, g) {
			continue
		}
		// Generic fallback: any dtype/layout via the widening accessors.
		for i := range p.Numel() {
			idx := tensor.Unravel(i, p.Shape())
			gv := g.AtF64(idx...)
			c := l.Beta1*m[i] + (1-l.Beta1)*gv // interpolate (β1)
			pv := p.AtF64(idx...)
			p.SetF64(pv-l.LR*(signf(c)+l.WeightDecay*pv), idx...) // sign step + decoupled wd
			//perfscan:ignore PS3084 declined-dtype generic fallback; not hot
			m[i] = l.Beta2*m[i] + (1-l.Beta2)*gv // momentum after (β2)
		}
	}
	return nil
}

func signf(x float64) float64 {
	switch {
	case x > 0:
		return 1
	case x < 0:
		return -1
	default:
		return 0
	}
}
