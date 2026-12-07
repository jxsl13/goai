package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

const cpuInvSqrt2Pi = 0.3989422804014327 // 1/√(2π), matches the reference's refInvSqrt2Pi

// geluGradF64 = g·(Φ(x)+x·φ(x)), Φ=0.5(1+erf(x/√2)), φ=(1/√2π)exp(−x²/2) — the exact reference form.
func geluGradF64(x, g float64) float64 {
	phi := 0.5 * (1 + math.Erf(x/math.Sqrt2))
	pdf := cpuInvSqrt2Pi * math.Exp(-0.5*x*x)
	return g * (phi + x*pdf)
}

func geluBackwardF64KernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) == 2 && in[0].Dtype() == tensor.F64 && in[1].Dtype() == tensor.F64 && in[1].Shape().Equal(in[0].Shape()) {
		xc, gc := in[0].Contiguous(), in[1].Contiguous()
		dx := tensor.NewOn(ctx.Device(), tensor.F64, in[0].Shape())
		xs, gs, ds := xc.Storage().F64(), gc.Storage().F64(), dx.Storage().F64()
		parallel(len(ds), func(lo, hi int) {
			switch {
			case vexpF64Fast:
				vgeluGradF64(ds[lo:hi], xs[lo:hi], gs[lo:hi])
			case runtime.GOARCH == "arm64" && hi-lo >= 16:
				geluGradF64Batch(ds[lo:hi], xs[lo:hi], gs[lo:hi])
			default:
				for i := lo; i < hi; i++ {
					ds[i] = geluGradF64(xs[i], gs[i])
				}
			}
		})
		return []*tensor.Tensor{dx}, nil
	}
	return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpGELUBackward, in, attrs)
}

// Use the gradient destination to hold the Gaussian factors until the
// error function and cotangent are available.
func geluGradF64Batch(dst, x, grad []float64) {
	for i, value := range x {
		dst[i] = -0.5 * value * value
	}
	if !simd.TryExpScaledF64Exact(dst, dst, 1) {
		for i, value := range dst {
			dst[i] = math.Exp(value)
		}
	}
	if geluMostlyCentral(x) {
		for i, value := range x {
			dst[i] = geluGradFromGaussian(value, grad[i], geluErf(value/math.Sqrt2), dst[i])
		}
		return
	}
	for i, value := range x {
		dst[i] = geluGradFromGaussian(value, grad[i], math.Erf(value/math.Sqrt2), dst[i])
	}
}

func geluGradFromGaussian(x, grad, erf, gaussian float64) float64 {
	// Round Φ before the final accumulation, as geluGradF64 does.
	phi := float64(0.5 * (1 + erf))
	pdf := cpuInvSqrt2Pi * gaussian
	return grad * (phi + x*pdf)
}

// siluBackwardF64KernelCPU stores each sigmoid temporarily in the gradient
// destination, then replaces it with g·σ(x)(1+x(1−σ(x))).
func siluBackwardF64KernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) == 2 && in[0].Dtype() == tensor.F64 && in[1].Dtype() == tensor.F64 && in[1].Shape().Equal(in[0].Shape()) {
		xc, gc := in[0].Contiguous(), in[1].Contiguous()
		dx := tensor.NewOn(ctx.Device(), tensor.F64, in[0].Shape())
		xs, gs, ds := xc.Storage().F64(), gc.Storage().F64(), dx.Storage().F64()
		parallel(len(ds), func(lo, hi int) {
			vsigmoidF64(ds[lo:hi], xs[lo:hi]) // vectorized σ(x)
			for i := lo; i < hi; i++ {
				si := ds[i]
				ds[i] = gs[i] * si * (1 + xs[i]*(1-si))
			}
		})
		return []*tensor.Tensor{dx}, nil
	}
	return backend.Execute(ctx.WithBackend(backend.Reference()).WithRecorder(nil), backend.OpSiLUBackward, in, attrs)
}

func init() {
	//perfscan:ignore PS3052 false-positive: kernel registration init, one-time
	std.add(backend.OpGELUBackward, tensor.F64, geluBackwardF64KernelCPU)
	std.add(backend.OpSiLUBackward, tensor.F64, siluBackwardF64KernelCPU)
}
