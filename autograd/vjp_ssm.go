package autograd

import (
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/internal/ssm"
	"github.com/jxsl13/goai/tensor"
)

// Mamba selective-scan VJP (Gu & Dao 2023, §R76). The forward carries a state
// h[t,d,n] = Ā·h[t-1] + Δ·B·u forward in time; the backward is the matching
// REVERSE-time scan. With Ā = exp(Δ·A) and dy the upstream gradient:
//
//	dh[t] = Cᵀ·dy[t] + Ā[t+1]·dh[t+1]        (reverse recurrence, dh[L]=0)
//	dC[t,n]  = Σ_d h[t,d,n]·dy[t,d]
//	du[t,d]  = D_skip[d]·dy[t,d] + Σ_n dh[t,d,n]·Δ[t,d]·B[t,n]
//	dB[t,n]  = Σ_d dh[t,d,n]·Δ[t,d]·u[t,d]
//	dA[d,n]  = Σ_t dh[t,d,n]·h[t-1,d,n]·Δ[t,d]·Ā[t,d,n]
//	dΔ[t,d]  = Σ_n dh[t,d,n]·( h[t-1,d,n]·A[d,n]·Ā[t,d,n] + B[t,n]·u[t,d] )
//	dD_skip[d] = Σ_t u[t,d]·dy[t,d]
//
// This is the exact gradient of the forward scan, so it passes a finite-difference
// check (§V2). D_skip is optional (5- or 6-input op).
//
// Each channel carries independent state across time. The FP32 and FP64
// paths allow different types for the transition, skip and token matrices.
// Other types retain the scalar accessor implementation.
func init() {
	RegisterVJP(backend.OpSSM, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		u, delta, A, B, C := in[0], in[1], in[2], in[3], in[4]
		hasSkip := len(in) == 6
		L, D := u.Shape()[0], u.Shape()[1]
		N := A.Shape()[1]
		idx := func(t, d, n int) int { return (t*D+d)*N + n }

		du := tensor.New(u.Dtype(), u.Shape())
		ddelta := tensor.New(delta.Dtype(), delta.Shape())
		dA := tensor.New(A.Dtype(), A.Shape())
		dB := tensor.New(B.Dtype(), B.Shape())
		dC := tensor.New(C.Dtype(), C.Shape())
		var dskipT *tensor.Tensor
		if hasSkip {
			dskipT = tensor.New(in[5].Dtype(), in[5].Shape())
		}

		grads := func() []*tensor.Tensor {
			gr := []*tensor.Tensor{du, ddelta, dA, dB, dC}
			if hasSkip {
				gr = append(gr, dskipT)
			}
			return gr
		}

		if uc, dc, bc, cc, ok := ssm.Dense(in); ok && g.Dtype() == u.Dtype() {
			if L == 0 || D == 0 {
				return grads(), nil
			}
			var skip *tensor.Tensor
			if hasSkip {
				skip = in[5]
			}
			if uc.Dtype() == tensor.F32 {
				ssmVJPScan(uc.Storage().F32(), dc.Storage().F32(), bc.Storage().F32(), cc.Storage().F32(), g.Contiguous().Storage().F32(),
					du.Storage().F32(), ddelta.Storage().F32(), dB.Storage().F32(), dC.Storage().F32(), A, dA, skip, dskipT, L, D, N)
			} else {
				// Only heterogeneous token matrices need temporary wide outputs.
				us, ds, bs, cs := ssmGrad64(du), ssmGrad64(ddelta), ssmGrad64(dB), ssmGrad64(dC)
				ssmVJPScan(uc.Storage().F64(), dc.Storage().F64(), bc.Storage().F64(), cc.Storage().F64(), ssm.Wide(g).Storage().F64(),
					us, ds, bs, cs, A, dA, skip, dskipT, L, D, N)
				storeSSMGrad64(du, us)
				storeSSMGrad64(ddelta, ds)
				storeSSMGrad64(dB, bs)
				storeSSMGrad64(dC, cs)
			}
			return grads(), nil
		}

		// Generic fallback for other dtypes.
		//perfscan:ignore PS3028 generic fallback scratch alloc, exotic-dtype path
		abar := make([]float64, L*D*N)
		//perfscan:ignore PS3028 generic fallback h alloc, exotic-dtype path
		h := make([]float64, L*D*N)
		state := make([]float64, D*N)
		for t := range L {
			for d := range D {
				dtv := delta.AtF64(t, d)
				ut := u.AtF64(t, d)
				for n := range N {
					ab := math.Exp(dtv * A.AtF64(d, n))
					hv := ab*state[d*N+n] + dtv*B.AtF64(t, n)*ut
					abar[idx(t, d, n)] = ab
					h[idx(t, d, n)] = hv
					state[d*N+n] = hv
				}
			}
		}

		dhNext := make([]float64, D*N) // dh[t+1]; starts at dh[L]=0
		dht := make([]float64, D*N)
		for t := L - 1; t >= 0; t-- {
			//perfscan:ignore PS3040,PS3067 generic exotic-dtype fallback loop, fast paths handle F64/F32 | exotic-dtype fallback d-loop, declined-dtype b
			for d := range D {
				gy := g.AtF64(t, d)
				dtv := delta.AtF64(t, d)
				ut := u.AtF64(t, d)
				var duTD, ddeltaTD float64
				for n := range N {
					dh := C.AtF64(t, n) * gy
					if t < L-1 {
						dh += abar[idx(t+1, d, n)] * dhNext[d*N+n]
					}
					dht[d*N+n] = dh

					hPrev := 0.0
					if t > 0 {
						hPrev = h[idx(t-1, d, n)]
					}
					ab := abar[idx(t, d, n)]
					bt := B.AtF64(t, n)

					dC.SetF64(dC.AtF64(t, n)+h[idx(t, d, n)]*gy, t, n)
					dB.SetF64(dB.AtF64(t, n)+dh*dtv*ut, t, n)
					dA.SetF64(dA.AtF64(d, n)+dh*hPrev*dtv*ab, d, n)
					duTD += dh * dtv * bt
					ddeltaTD += dh * (hPrev*A.AtF64(d, n)*ab + bt*ut)
				}
				if hasSkip {
					duTD += in[5].AtF64(d) * gy
					dskipT.SetF64(dskipT.AtF64(d)+ut*gy, d)
				}
				du.SetF64(duTD, t, d)
				ddelta.SetF64(ddeltaTD, t, d)
			}
			copy(dhNext, dht)
		}
		return grads(), nil
	})
}

func ssmGrad64(t *tensor.Tensor) []float64 {
	if t.Dtype() == tensor.F64 {
		return t.Storage().F64()
	}
	return make([]float64, t.Numel())
}

func storeSSMGrad64(t *tensor.Tensor, src []float64) {
	if t.Dtype() == tensor.F32 {
		dst := t.Storage().F32()
		for i, v := range src {
			dst[i] = float32(v)
		}
	}
}

var ssmScratch = sync.Pool{New: func() any { return new([]float64) }}

// Each worker recomputes one channel's history at a time. Only dB
// and dC cross channels. Their FP64 partials are folded in band order,
// rounding at each band store for FP32 destinations. This changes low
// bits relative to the old mixed loop that rounded on every addition.
func ssmVJPScan[T float32 | float64](
	us, ds, bs, cs, gs []T,
	dus, ddeltas, dBs, dCs []T,
	a, da, skip, dskip *tensor.Tensor,
	L, D, N int,
) {
	nw := runtime.GOMAXPROCS(0)
	if nw > D {
		nw = D
	}
	if nw < 1 || D*L*N < 1<<15 {
		nw = 1
	}
	chunk := (D + nw - 1) / nw
	nBands := (D + chunk - 1) / chunk
	// The first two matrices per band are reduction partials. The
	// remaining scratch is overwritten for every channel.
	matrix := L * N
	bandSize := 4*matrix + 4*N
	buf := ssmScratch.Get().(*[]float64)
	size := nBands * bandSize
	if cap(*buf) < size {
		*buf = make([]float64, size)
	}
	// Retain at most 8 MiB per pooled workspace.
	if cap(*buf) <= 1<<20 {
		defer ssmScratch.Put(buf)
	}
	data := (*buf)[:size]
	run := func(band int) {
		dlo := band * chunk
		dhi := min(dlo+chunk, D)
		scratch := data[band*bandSize:][:bandSize]
		dBp, dCp := scratch[:matrix], scratch[matrix:2*matrix]
		clear(scratch[:2*matrix])
		abar, h := scratch[2*matrix:3*matrix], scratch[3*matrix:4*matrix+N]
		// The initial hidden row remains zero throughout the band.
		clear(h[:N])
		tail := scratch[4*matrix+N:]
		asrow, dhNext, dAloc := tail[:N], tail[N:2*N], tail[2*N:]
		for d := dlo; d < dhi; d++ {
			var sk float64
			if skip != nil {
				sk = skip.AtF64(d)
			}
			// recompute the forward for this channel (Ā, h saved per timestep)
			for n := 0; n < N; n++ {
				asrow[n] = a.AtF64(d, n)
			}
			for t := 0; t < L; t++ {
				dtv := float64(ds[t*D+d])
				ut := float64(us[t*D+d])
				row := t * N
				abrow := abar[row:][:N]
				simd.ExpScaledF64(abrow, asrow, dtv)
				prev, cur := h[row:][:N], h[row+N:][:N]
				bt := bs[row:][:N]
				for n, ab := range abrow {
					cur[n] = ab*prev[n] + dtv*float64(bt[n])*ut
				}
			}
			// reverse-time scan; dhNext[n] carries dh[t+1] (overwritten in place
			// since dh[t,n] reads only dhNext[n] of the same n).
			for n := 0; n < N; n++ {
				dhNext[n] = 0
				dAloc[n] = 0
			}
			var dskipAcc float64
			for t := L - 1; t >= 0; t-- {
				gy := float64(gs[t*D+d])
				dtv := float64(ds[t*D+d])
				ut := float64(us[t*D+d])
				row := t * N
				var duTD, ddeltaTD float64
				prev, cur := h[row:][:N], h[row+N:][:N]
				abrow := abar[row:][:N]
				br, cr := bs[row:][:N], cs[row:][:N]
				dbr, dcr := dBp[row:][:N], dCp[row:][:N]
				for n, ab := range abrow {
					dh := float64(cr[n]) * gy
					if t < L-1 {
						dh += abar[row+N+n] * dhNext[n]
					}
					hPrev := prev[n]
					bt := float64(br[n])
					dcr[n] += cur[n] * gy
					dbr[n] += dh * dtv * ut
					dAloc[n] += dh * hPrev * dtv * ab
					duTD += dh * dtv * bt
					ddeltaTD += dh * (hPrev*asrow[n]*ab + bt*ut)
					dhNext[n] = dh
				}
				if skip != nil {
					duTD += sk * gy
					dskipAcc += ut * gy
				}
				dus[t*D+d] = T(duTD)
				ddeltas[t*D+d] = T(ddeltaTD)
			}
			for n := 0; n < N; n++ {
				da.SetF64(dAloc[n], d, n)
			}
			if skip != nil {
				dskip.SetF64(dskipAcc, d)
			}
		}
	}
	if nBands == 1 {
		run(0)
	} else {
		var wg sync.WaitGroup
		for band := range nBands {
			wg.Go(func() { run(band) })
		}
		wg.Wait()
	}

	// Reduce the per-band dB/dC partials in band order (deterministic given nw).
	for band := 0; band < nBands; band++ {
		part := data[band*bandSize:][:2*matrix]
		dBp, dCp := part[:matrix], part[matrix:]
		for i := 0; i < L*N; i++ {
			dBs[i] = T(float64(dBs[i]) + dBp[i])
			dCs[i] = T(float64(dCs[i]) + dCp[i])
		}
	}
}
