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

func TestPrimeConvolution(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 711))
	for n := 11; n <= 4096; n += 2 {
		if smoothLength(n-1) != n-1 {
			continue
		}
		prime := true
		for i := 2; i*i <= n; i++ {
			if n%i == 0 {
				prime = false
				break
			}
		}
		p := newCPUAxis(n)
		if prime != (p.rader != nil) {
			t.Fatalf("n=%d wrong convolution plan", n)
		}
		if !prime {
			continue
		}
		if p.work != 2*n || len(p.kernel) != n-1 {
			t.Fatalf("n=%d workspace %d", n, p.work)
		}
		seen := make([]bool, n)
		for _, k := range p.rader {
			if k <= 0 || k >= n || seen[k] {
				t.Fatalf("n=%d invalid frequency %d", n, k)
			}
			seen[k] = true
		}
		ref := AxisPlan(n)
		want := make([]complex128, ref.WorkSize())
		work := make([]complex128, p.work)
		for i := range n {
			want[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		copy(work, want[:n])
		for i := n; i < len(work); i++ {
			work[i] = complex(math.NaN(), math.NaN())
		}
		got := p.apply(work)
		ref.Apply(want, false)
		for k, v := range got {
			if !(cmplx.Abs(v-want[k]) < 1e-10) {
				t.Fatalf("n=%d frequency %d: %v vs %v", n, k, v, want[k])
			}
		}
	}
	for _, n := range []int{107, 167, 221, 4097} {
		if newCPUAxis(n).rader != nil {
			t.Fatalf("unexpected Rader plan for %d", n)
		}
	}
}

func TestConjugateProduct(t *testing.T) {
	rng := rand.New(rand.NewPCG(12, 717))
	for n := 0; n < 40; n++ {
		v, kernel := make([]complex128, n+2), make([]complex128, n)
		for i := range v {
			v[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		for i := range kernel {
			kernel[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		want := slices.Clone(v)
		for i, k := range kernel {
			want[i+1] = cmplx.Conj(want[i+1] * k)
		}
		conjugateProduct(v[1:n+1], kernel)
		if v[0] != want[0] || v[n+1] != want[n+1] {
			t.Fatal("overwritten guard", n)
		}
		for i, z := range v {
			if !(cmplx.Abs(z-want[i]) <= 1e-14) {
				t.Fatal(n, i, z, want[i])
			}
		}
	}
}

func BenchmarkConjugateProduct(b *testing.B) {
	for _, n := range []int{16, 126, 256, 1200, 4096} {
		src, kernel := make([]complex128, n), make([]complex128, n)
		for i := range src {
			src[i] = complex(2, 1)
			kernel[i] = phase(float64(i))
		}
		b.Run(fmt.Sprintf("%d/native", n), func(b *testing.B) {
			for b.Loop() {
				conjugateProduct(src, kernel)
			}
		})
		b.Run(fmt.Sprintf("%d/scalar", n), func(b *testing.B) {
			for b.Loop() {
				for i, v := range kernel {
					src[i] = cmplx.Conj(src[i] * v)
				}
			}
		})
	}
}

func TestOddFFTPlaneIsolation(t *testing.T) {
	for _, shape := range []tensor.Shape{{5, 3, 11}, {3, 21, 45}, {2, 127, 257}, {2, 128, 113}, {3, 5, 167}, {2, 32, 63}} {
		size := shape[1] * shape[2]
		data := make([]float64, shape.Numel())
		for i := range size {
			data[i] = math.Sin(float64(i) * .07)
		}
		x := tensor.FromFloat64(shape, data)
		for _, norm := range []backend.FFTNorm{backend.FFTForward, backend.FFTBackward, backend.FFTOrtho} {
			g, err := Validate([]*tensor.Tensor{x}, backend.FFT2Attrs{Norm: norm}, false)
			if err != nil {
				t.Fatal(err)
			}
			y := Transform(tensor.CPU(), g, true)
			serial := Transform(tensor.CPU(), g, false)
			if !slices.Equal(y.Storage().F64(), serial.Storage().F64()) {
				t.Fatalf("partition changed %v", shape)
			}
			for _, v := range y.Storage().F64()[g.Height*(g.Width/2+1)*2:] {
				if v != 0 {
					t.Fatalf("plane leak %v", shape)
				}
			}
			inv, err := Validate([]*tensor.Tensor{y}, backend.FFT2Attrs{Norm: norm, Width: g.Width}, true)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range Transform(tensor.CPU(), inv, true).Storage().F64() {
				if !(math.Abs(data[i]-v) < 1e-11) {
					t.Fatalf("shape %v norm %v index %d", shape, norm, i)
				}
			}
		}
	}
}

func TestOddRowsLargeImpulse(t *testing.T) {
	const n = 17
	p := cpuPlan(n)
	x := make([]float64, 2*n)
	x[0] = math.MaxFloat64 * .75
	out := make([]complex128, n+1)
	oddForward(x, out, make([]complex128, p.work), p, 1, n/2+1)
	for i, v := range out {
		want := 0.
		if i <= n/2 {
			want = x[0]
		}
		if v != complex(want, 0) {
			t.Fatalf("bin %d got %v want %g", i, v, want)
		}
	}
}
