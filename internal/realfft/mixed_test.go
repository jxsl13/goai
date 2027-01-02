package realfft

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestSmoothLength(t *testing.T) {
	smooth := func(n int) bool {
		for _, r := range []int{2, 3, 5, 7} {
			for n%r == 0 {
				n /= r
			}
		}
		return n == 1
	}
	want := 1
	for n := 1; n <= 8192; n++ {
		if want < n {
			want = n
			for !smooth(want) {
				want++
			}
		}
		if got := smoothLength(n); got != want {
			t.Fatalf("n=%d got %d want %d", n, got, want)
		}
	}
}

func TestCPUAxisDirect(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 232))
	for n := 1; n <= 150; n++ {
		p := cpuPlan(n)
		input := make([]complex128, n)
		work := make([]complex128, p.work)
		for i := range input {
			input[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		for i := range work {
			work[i] = complex(math.NaN(), math.NaN())
		}
		copy(work, input)
		got := p.apply(work)
		for k := range n {
			var want complex128
			for i, v := range input {
				want += v * cmplx.Rect(1, -2*math.Pi*float64(k*i%n)/float64(n))
			}
			if !(cmplx.Abs(got[k]-want) < 1e-11) {
				t.Fatalf("n=%d k=%d got %v want %v", n, k, got[k], want)
			}
		}
	}
}

func TestCPUAxisAgainstRadixTwoAndBluestein(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 18))
	for _, n := range []int{192, 224, 256, 257, 343, 400, 480, 512, 720, 1080, 1296, 2048, 4093, 4096, 4320} {
		p, ref := cpuPlan(n), AxisPlan(n)
		work := make([]complex128, p.work)
		want := make([]complex128, ref.WorkSize())
		for i := range n {
			work[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		copy(want, work[:n])
		got := p.apply(work)
		ref.Apply(want, false)
		for k, v := range got {
			if !(cmplx.Abs(v-want[k]) < 1e-10) {
				t.Fatalf("n=%d k=%d got %v want %v", n, k, v, want[k])
			}
		}
	}
}

func TestImageFFTRoundTrip(t *testing.T) {
	for _, shape := range []tensor.Shape{{2, 1, 1}, {5, 1, 23}, {4, 32, 1}, {2, 27, 42}, {1, 127, 193}, {2, 128, 64}, {3, 49, 75}, {1, 256, 300}, {2, 135, 225}, {1, 243, 243}, {1, 125, 125}, {2, 150, 250}} {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(uint64(shape.Numel()), 19))
			input := make([]float64, shape.Numel())
			for i := range input {
				input[i] = rng.NormFloat64()
			}
			x := tensor.FromFloat64(shape, input)
			for _, norm := range []backend.FFTNorm{backend.FFTOrtho, backend.FFTForward, backend.FFTBackward} {
				g, err := Validate([]*tensor.Tensor{x}, backend.FFT2Attrs{Norm: norm}, false)
				if err != nil {
					t.Fatal(err)
				}
				f := Transform(tensor.CPU(), g, true)
				serial := Transform(tensor.CPU(), g, false)
				if !slices.Equal(f.Storage().F64(), serial.Storage().F64()) {
					t.Fatal("parallel spectrum differs")
				}
				inv, err := Validate([]*tensor.Tensor{f}, backend.FFT2Attrs{Norm: norm, Width: g.Width}, true)
				if err != nil {
					t.Fatal(err)
				}
				result := Transform(tensor.CPU(), inv, true)
				for i, v := range result.Storage().F64() {
					if !(math.Abs(v-input[i]) < 1e-11) {
						t.Fatalf("norm=%v index=%d got %g want %g", norm, i, v, input[i])
					}
				}
			}
		})
	}
}
