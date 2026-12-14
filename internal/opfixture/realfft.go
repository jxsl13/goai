package opfixture

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CheckRealFFT compares both directions with direct DFTs, including odd
// widths, batched strided input, and independently modified spectra.
func CheckRealFFT(t *testing.T, be backend.Backend, dtype tensor.Dtype, tolerance float64) {
	t.Helper()
	ctx := backend.NewContext().WithBackend(be)
	for _, op := range []backend.Op{backend.OpRFFT2, backend.OpIRFFT2} {
		if _, ok := be.Kernel(op, dtype); !ok {
			t.Fatalf("%s has no %v %v kernel", be.Name(), dtype, op)
		}
	}
	for _, size := range [][2]int{{1, 1}, {3, 5}, {4, 8}, {1, 6}, {5, 1}} {
		h, w := size[0], size[1]
		t.Run(fmt.Sprintf("%dx%d", h, w), func(t *testing.T) {
			const planes = 2
			raw := make([]float64, planes*h*w)
			for i := range raw {
				raw[i] = float64(i*13%37-18) / 16
			}
			x, err := tensor.FromFloat64(tensor.Shape{planes, w, h}, raw).Cast(dtype).Transpose(1, 2)
			if err != nil {
				t.Fatal(err)
			}
			xdata := x.Contiguous().Cast(tensor.F64).Storage().F64()
			for _, norm := range []backend.FFTNorm{backend.FFTBackward, backend.FFTForward, backend.FFTOrtho} {
				f, err := backend.Execute(ctx, backend.OpRFFT2, []*tensor.Tensor{x}, backend.FFT2Attrs{Norm: norm})
				if err != nil {
					t.Fatal(err)
				}
				half := w/2 + 1
				checkFFTOutput(t, f[0], tensor.Shape{planes, h, half, 2}, directRealDFT(xdata, planes, h, w, norm), tolerance)

				result, err := backend.Execute(ctx, backend.OpIRFFT2, f, backend.FFT2Attrs{Norm: norm, Width: w})
				if err != nil {
					t.Fatal(err)
				}
				checkFFTOutput(t, result[0], tensor.Shape{planes, h, w}, xdata, tolerance)

				// The spectral weights in a Fourier layer can change both
				// components, including the boundary frequency columns.
				spectrum := make([]float64, planes*h*half*2)
				for i := range spectrum {
					spectrum[i] = float64(i*11%31-15) / 32
				}
				input := tensor.FromFloat64(tensor.Shape{planes, h, half, 2}, spectrum).Cast(dtype)
				result, err = backend.Execute(ctx, backend.OpIRFFT2, []*tensor.Tensor{input}, backend.FFT2Attrs{Norm: norm, Width: w})
				if err != nil {
					t.Fatal(err)
				}
				checkFFTOutput(t, result[0], tensor.Shape{planes, h, w}, directHermitianDFT(spectrum, planes, h, w, norm), tolerance)
			}
		})
	}
}

func checkFFTOutput(t *testing.T, out *tensor.Tensor, shape tensor.Shape, expected []float64, tolerance float64) {
	t.Helper()
	if !out.Shape().Equal(shape) {
		t.Fatalf("shape %v, want %v", out.Shape(), shape)
	}
	for i, v := range out.Contiguous().Cast(tensor.F64).Storage().F64() {
		if err := math.Abs(v - expected[i]); !(err <= tolerance*max(1, math.Abs(expected[i]))) {
			t.Fatalf("index %d: result %g, direct DFT %g", i, v, expected[i])
		}
	}
}

func dftScale(norm backend.FFTNorm, n int, inverse bool) float64 {
	switch norm {
	case backend.FFTOrtho:
		return 1 / math.Sqrt(float64(n))
	case backend.FFTBackward:
		if inverse {
			return 1 / float64(n)
		}
	case backend.FFTForward:
		if !inverse {
			return 1 / float64(n)
		}
	}
	return 1
}

func directRealDFT(input []float64, planes, h, w int, norm backend.FFTNorm) []float64 {
	half := w/2 + 1
	out := make([]float64, planes*h*half*2)
	scale := dftScale(norm, h*w, false)
	for p := range planes {
		for ky := range h {
			for kx := range half {
				var sum complex128
				for y := range h {
					for x := range w {
						angle := -2 * math.Pi * (float64(ky*y)/float64(h) + float64(kx*x)/float64(w))
						sum += complex(input[(p*h+y)*w+x], 0) * cmplx.Exp(complex(0, angle))
					}
				}
				at := 2 * ((p*h+ky)*half + kx)
				out[at], out[at+1] = real(sum)*scale, imag(sum)*scale
			}
		}
	}
	return out
}

func directHermitianDFT(input []float64, planes, h, w int, norm backend.FFTNorm) []float64 {
	half := w/2 + 1
	out := make([]float64, planes*h*w)
	scale := dftScale(norm, h*w, true)
	for p := range planes {
		for y := range h {
			for x := range w {
				var sum complex128
				for ky := range h {
					for kx := range w {
						my, mx := ky, kx
						if kx >= half {
							my, mx = (h-ky)%h, w-kx
						}
						at := 2 * ((p*h+my)*half + mx)
						v := complex(input[at], input[at+1])
						if kx >= half {
							v = cmplx.Conj(v)
						}
						angle := 2 * math.Pi * (float64(ky*y)/float64(h) + float64(kx*x)/float64(w))
						sum += v * cmplx.Exp(complex(0, angle))
					}
				}
				out[(p*h+y)*w+x] = real(sum) * scale
			}
		}
	}
	return out
}
