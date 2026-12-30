package autograd

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Knowledge-distillation VJP (Hinton et al. 2015). With p = softmax(z_t/T),
// q = softmax(z_s/T) and loss = mean_b T²·KL(p‖q), the gradient of the soft
// cross-entropy w.r.t. the student logits is (1/T)(q−p); the T² prefactor makes
// it T·(q−p), so the soft loss keeps a magnitude comparable to the hard loss
// across temperatures (paper §2, §R51):
//
//	∂loss/∂z_sᵢ = (g/B)·T·(qᵢ − pᵢ)
//
// The teacher logits are frozen → nil gradient.
func init() {
	RegisterVJP(backend.OpDistill, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		zs, zt := in[0], in[1]
		pX, _ := attrs.(backend.DistillAttrs)
		temp := pX.WithDefaults().Temperature
		b, c := zs.Shape()[0], zs.Shape()[1]
		gv := g.AtF64()
		scale := gv * temp / float64(b)

		gs := tensor.New(zs.Dtype(), zs.Shape())
		switch {
		case zs.Dtype() == tensor.F64 && zt.Dtype() == tensor.F64:
			distillGradRows(gs.Storage().F64(), zs.Contiguous().Storage().F64(), zt.Contiguous().Storage().F64(), b, c, temp, scale)
			return []*tensor.Tensor{gs, nil}, nil
		case zs.Dtype() == tensor.F32 && zt.Dtype() == tensor.F32:
			distillGradRows(gs.Storage().F32(), zs.Contiguous().Storage().F32(), zt.Contiguous().Storage().F32(), b, c, temp, scale)
			return []*tensor.Tensor{gs, nil}, nil
		}

		for i := range b {
			p := softmaxRowT(zt, i, c, temp)
			q := softmaxRowT(zs, i, c, temp)
			for j := range c {
				gs.SetF64(scale*(q[j]-p[j]), i, j)
			}
		}
		return []*tensor.Tensor{gs, nil}, nil // teacher frozen
	})
}

// Widen the logits at use. Workers only need private teacher and student
// probability rows and write disjoint student gradient ranges.
func distillGradRows[T float32 | float64](ds, zss, zts []T, b, c int, temp, scale float64) {
	distillParallelRows(b, c, func() [2][]float64 {
		return [2][]float64{make([]float64, c), make([]float64, c)}
	}, func(lo, hi int, s [2][]float64) {
		p, q := s[0], s[1]
		for i := lo; i < hi; i++ {
			base := i * c
			simd.TemperatureSoftmaxExact(p, zts[base:base+c], temp)
			simd.TemperatureSoftmaxExact(q, zss[base:base+c], temp)
			for j := range c {
				ds[base+j] = T(scale * (q[j] - p[j]))
			}
		}
	})
}

// distillParallelRows runs body over b independent batch rows, claiming them from a cursor rather
// than dealing one equal chunk per worker. An equal split waits for the slowest chunk, and four of
// this host's twelve cores are efficiency cores (§PS3011).
//
// The scratch comes from newScratch, called ONCE PER WORKER rather than once per claim. That is not
// a detail: a first version left the allocations inside body and the cursor invoked it 32 times
// where the split invoked it 12, which bought -7.4% on time at the cost of +26% bytes and +50%
// allocations. Claiming is only worth it when the per-claim cost is the work itself.
//
// Serial below a small work threshold (b·workPerRow) so tiny batches skip the fork/join. Row writes
// are disjoint, so which worker retires a row cannot change its arithmetic — bit-identical.
func distillParallelRows[S any](b, workPerRow int, newScratch func() S, body func(rlo, rhi int, s S)) {
	nw := runtime.GOMAXPROCS(0)
	if nw > b {
		nw = b
	}
	if nw <= 1 || b*workPerRow < 1<<15 {
		body(0, b, newScratch())
		return
	}
	const grain = 4 // rows per claim
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nw)
	for range nw {
		go func() {
			defer wg.Done()
			s := newScratch()
			for {
				lo := int(next.Add(grain)) - grain
				if lo >= b {
					return
				}
				hi := min(lo+grain, b)
				body(lo, hi, s)
			}
		}()
	}
	wg.Wait()
}

// softmaxRowT returns the stable softmax of row i of z scaled by 1/temp.
//
//perfscan:ignore PS3033 softmaxRowT alloc on declined-dtype fallback; fast path hoists
func softmaxRowT(z *tensor.Tensor, i, c int, temp float64) []float64 {
	m := math.Inf(-1)
	for j := range c {
		if v := z.AtF64(i, j) / temp; v > m {
			m = v
		}
	}
	out := make([]float64, c)
	var sum float64
	//perfscan:ignore PS3066 false-positive: softmax max/exp/sum passes have data dependency
	for j := range c {
		e := math.Exp(z.AtF64(i, j)/temp - m)
		out[j] = e
		sum += e
	}
	for j := range c {
		out[j] /= sum
	}
	return out
}
