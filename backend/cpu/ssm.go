package cpu

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/internal/ssm"
	"github.com/jxsl13/goai/tensor"
)

// The native FP64 scan keeps its backend-specific vectorization. Other
// floating-point combinations use a typed scan with FP64 state and exact
// exponentials, preserving the reference's order within each channel.
func ssmKernelCPU(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) < 5 || len(in) > 6 {
		return nil, fmt.Errorf("cpu: ssm wants (u,delta,A,B,C[,D_skip]), got %d inputs", len(in))
	}
	u, delta, A, B, C := in[0], in[1], in[2], in[3], in[4]
	var dskip *tensor.Tensor
	if len(in) == 6 {
		dskip = in[5]
	}
	if u.Ndim() != 2 || delta.Ndim() != 2 || A.Ndim() != 2 || B.Ndim() != 2 || C.Ndim() != 2 {
		return nil, fmt.Errorf("cpu: ssm needs rank-2 inputs")
	}
	L, D := u.Shape()[0], u.Shape()[1]
	N := A.Shape()[1]
	if !delta.Shape().Equal(u.Shape()) {
		return nil, fmt.Errorf("cpu: ssm delta %v != u %v", delta.Shape(), u.Shape())
	}
	if A.Shape()[0] != D {
		return nil, fmt.Errorf("cpu: ssm A rows %d != D %d", A.Shape()[0], D)
	}
	if B.Shape()[0] != L || B.Shape()[1] != N || !C.Shape().Equal(B.Shape()) {
		return nil, fmt.Errorf("cpu: ssm B/C must be [%d,%d], got %v/%v", L, N, B.Shape(), C.Shape())
	}
	if dskip != nil && (dskip.Ndim() != 1 || dskip.Shape()[0] != D) {
		return nil, fmt.Errorf("cpu: ssm D_skip must be [%d], got %v", D, dskip.Shape())
	}

	out := tensor.NewOn(ctx.Device(), u.Dtype(), u.Shape())
	if L == 0 || D == 0 {
		return []*tensor.Tensor{out}, nil
	}
	if uc, dc, bc, cc, ok := ssm.Dense(in); ok {
		if uc.Dtype() == tensor.F32 {
			ssmTypedForward(uc.Storage().F32(), dc.Storage().F32(), bc.Storage().F32(), cc.Storage().F32(), out.Storage().F32(), A, dskip, L, D, N)
		} else if (runtime.GOARCH != "arm64" || f32NativeKernels) &&
			u.Dtype() == tensor.F64 && delta.Dtype() == tensor.F64 && A.Dtype() == tensor.F64 &&
			B.Dtype() == tensor.F64 && C.Dtype() == tensor.F64 && (dskip == nil || dskip.Dtype() == tensor.F64) {
			var dsk []float64
			if dskip != nil {
				dsk = dskip.Contiguous().Storage().F64()
			}
			h := make([]float64, D*N)
			ssmParallelScanF64(uc.Storage().F64(), dc.Storage().F64(), A.Contiguous().Storage().F64(), bc.Storage().F64(), cc.Storage().F64(), dsk, out.Storage().F64(), h, L, D, N)
		} else if u.Dtype() == tensor.F32 {
			ssmTypedForward(uc.Storage().F64(), dc.Storage().F64(), bc.Storage().F64(), cc.Storage().F64(), out.Storage().F32(), A, dskip, L, D, N)
		} else {
			ssmTypedForward(uc.Storage().F64(), dc.Storage().F64(), bc.Storage().F64(), cc.Storage().F64(), out.Storage().F64(), A, dskip, L, D, N)
		}
		return []*tensor.Tensor{out}, nil
	}
	h := make([]float64, D*N)
	// Generic fallback for other dtypes.
	for t := range L {
		//perfscan:ignore PS3067 init std.add F64; F64 hot path is simd.SSMScanF64 vectorized
		for d := range D {
			dt := delta.AtF64(t, d)
			ut := u.AtF64(t, d)
			var y float64
			for n := range N {
				abar := math.Exp(dt * A.AtF64(d, n))
				hv := abar*h[d*N+n] + dt*B.AtF64(t, n)*ut
				h[d*N+n] = hv
				y += C.AtF64(t, n) * hv
			}
			if dskip != nil {
				y += dskip.AtF64(d) * ut
			}
			out.SetF64(y, t, d)
		}
	}
	return []*tensor.Tensor{out}, nil
}

// ssmParallelScanF64 runs the selective scan across GOMAXPROCS goroutines, each owning a
// disjoint block of the D channels (each channel is an independent recurrence; the SIMD
// vectorizes the inner state-dim N reduction, so any D split keeps full vectorization).
// Chunks need no alignment (unlike WKV): channel d is scanned whole by one worker. Workers
// write disjoint out columns and disjoint h[d·N:] ranges → race-free, and each result is
// BIT-IDENTICAL to the single-threaded SSMScanF64 (TestSSMScanRangeF64BitExactVsWhole).
func ssmParallelScanF64(u, delta, as, bs, cs, dsk, out, h []float64, L, D, N int) {
	nw := runtime.GOMAXPROCS(0)
	//perfscan:ignore PS3011 exotic-dtype ref fallback; F64 path simd-vectorized
	chunk := (D + nw - 1) / nw
	if nw <= 1 || chunk >= D || L*D*N < 1<<15 {
		simd.SSMScanRangeF64(u, delta, as, bs, cs, dsk, out, h, L, D, N, 0, D)
		return
	}
	var wg sync.WaitGroup
	for lo := 0; lo < D; lo += chunk {
		hi := lo + chunk
		if hi > D {
			hi = D
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			simd.SSMScanRangeF64(u, delta, as, bs, cs, dsk, out, h, L, D, N, lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

func ssmTypedForward[T, O float32 | float64](u, delta, b, c []T, out []O, a, skip *tensor.Tensor, L, D, N int) {
	parallelWork(D, 8*L*max(1, N), func(lo, hi int) {
		buf := getF64Raw(3 * N)
		defer putF64(buf)
		h, ar, ab := (*buf)[:N], (*buf)[N:2*N], (*buf)[2*N:]
		for d := lo; d < hi; d++ {
			clear(h)
			for n := range N {
				ar[n] = a.AtF64(d, n)
			}
			var sk float64
			if skip != nil {
				sk = skip.AtF64(d)
			}
			for t := range L {
				i := t*D + d
				dt, x := float64(delta[i]), float64(u[i])
				if !simd.TryExpScaledF64Exact(ab, ar, dt) {
					for n, v := range ar {
						ab[n] = math.Exp(dt * v)
					}
				}
				br, cr := b[t*N:][:N], c[t*N:][:N]
				var y float64
				for n := range N {
					v := ab[n]*h[n] + dt*float64(br[n])*x
					h[n] = v
					y += float64(cr[n]) * v
				}
				if skip != nil {
					y += sk * x
				}
				out[i] = O(y)
			}
		}
	})
}

func init() {
	std.add(backend.OpSSM, tensor.F64, ssmKernelCPU)
	std.add(backend.OpSSM, tensor.F32, ssmKernelCPU)
}
