package autograd

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostdora"
	"github.com/jxsl13/goai/tensor"
)

// DoRA weight-decomposition VJP (Liu et al. 2024, arXiv:2402.09353 Eq. 5). With
// n[j] = ‖V[:,j]‖, W'[i,j] = m[j]·V[i,j]/n[j], and s[j] = Σ_i g[i,j]·V[i,j], the
// exact gradients (differentiating THROUGH the column norm) are:
//
//	∂m[j]   = s[j] / n[j]
//	∂V[a,j] = (m[j]/n[j])·( g[a,j] − V[a,j]·s[j]/n[j]² )
//
// This is the true gradient of the forward, so it passes a finite-difference
// gradient check (§V2). NOTE: the reference PEFT/DoRA implementation DETACHES the
// column norm in its backward (dropping the V·s/n² term) purely to save memory —
// a deliberate approximation; we compute the exact gradient instead, a documented
// divergence in the backward only (the forward is identical) (§R70).
func init() {
	RegisterVJP(backend.OpDoRAWeight, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		v, m := in[0], in[1]
		rows, cols := v.Shape()[0], v.Shape()[1]

		dv := tensor.New(v.Dtype(), v.Shape())
		dm := tensor.New(m.Dtype(), m.Shape())
		// Typed fast paths (dtype-switch once → []T, no per-element AtF64/SetF64;
		// column norm/sums stay f64; single stores round once, §base-perf/C25/§T642).
		vc, mc, gc := v.Contiguous(), m.Contiguous(), g.Contiguous()
		switch v.Dtype() {
		case tensor.F64:
			if mc.Dtype() == tensor.F64 && gc.Dtype() == tensor.F64 {
				vs, ms, gs := vc.Storage().F64(), mc.Storage().F64(), gc.Storage().F64()
				dvs, dms := dv.Storage().F64(), dm.Storage().F64()
				doraGrad(vs, ms, gs, dvs, dms, rows, cols)
				return []*tensor.Tensor{dv, dm}, nil
			}
		case tensor.F32:
			if mc.Dtype() == tensor.F32 && gc.Dtype() == tensor.F32 {
				vs, ms, gs := vc.Storage().F32(), mc.Storage().F32(), gc.Storage().F32()
				dvs, dms := dv.Storage().F32(), dm.Storage().F32()
				parallelBands(cols, 2*rows, func(lo, hi int) {
					hostdora.Gradient(dvs, vs, gs, ms[lo:hi], dms[lo:hi], nil, nil, nil, 1, rows, cols, lo, hi)
				})
				return []*tensor.Tensor{dv, dm}, nil
			}
		}
		for j := range cols { // generic fallback (exotic/mixed dtype)
			var ss, s float64
			for i := range rows {
				x := v.AtF64(i, j)
				ss += x * x
				s += g.AtF64(i, j) * x
			}
			n := math.Sqrt(ss)
			if n == 0 {
				continue // degenerate zero column → zero gradients
			}
			mj := m.AtF64(j)
			dm.SetF64(s/n, j)
			for i := range rows {
				dv.SetF64(mj/n*(g.AtF64(i, j)-v.AtF64(i, j)*s/(n*n)), i, j)
			}
		}
		return []*tensor.Tensor{dv, dm}, nil
	})
}

// Each worker owns a contiguous range of columns. Keep the row order of
// both reductions and the fp64 expression order, including for F32 inputs.
func doraGrad[T float32 | float64](v, m, g, dv, dm []T, rows, cols int) {
	parallelBands(cols, 2*rows, func(lo, hi int) {
		norms := make([]float64, hi-lo)
		dots := make([]float64, hi-lo)
		for i := range rows {
			base := i * cols
			for j, val := range v[base+lo : base+hi] {
				x := float64(val)
				norms[j] += x * x
				dots[j] += float64(g[base+lo+j]) * x
			}
		}
		scales := make([]float64, hi-lo)
		for j, ss := range norms {
			n := math.Sqrt(ss)
			norms[j] = n
			if n != 0 {
				dm[lo+j] = T(dots[j] / n)
				scales[j] = float64(m[lo+j]) / n
			}
		}
		for i := range rows {
			for j, n := range norms {
				if n == 0 {
					continue
				}
				k := i*cols + lo + j
				dv[k] = T(scales[j] * (float64(g[k]) - float64(v[k])*dots[j]/(n*n)))
			}
		}
	})
}
