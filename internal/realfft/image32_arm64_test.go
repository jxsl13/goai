//go:build !purego

package realfft

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func checkSingle(t *testing.T, got, want []float32) {
	t.Helper()
	var err2, ref2, peak, delta float64
	if len(got) != len(want) {
		t.Fatal("length mismatch")
	}
	for i, v := range got {
		d := float64(v) - float64(want[i])
		err2 += d * d
		ref2 += float64(want[i]) * float64(want[i])
		delta = max(delta, math.Abs(d))
		peak = max(peak, math.Abs(float64(want[i])))
	}
	if !(err2 <= 1e-12*ref2 && delta <= 2e-6*peak) {
		t.Fatalf("relative L2 %g max relative to peak %g", math.Sqrt(err2/ref2), delta/peak)
	}
}

func TestImage32Axes(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 210))
	for n := 64; n <= imageAxisLimit; n += 8 {
		p := axis32(n)
		m := n
		for _, r := range []int{2, 3, 5} {
			for m%r == 0 {
				m /= r
			}
		}
		if (p != nil) != (m == 1) {
			t.Fatalf("n=%d dispatch", n)
		}
		if p == nil {
			continue
		}
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			ref := cpuPlan(n)
			work := make([]complex128, ref.work)
			input := make([]float32, 2*n)
			for i := range n {
				input[2*i] = float32(rng.NormFloat64())
				input[2*i+1] = float32(rng.NormFloat64())
				work[i] = complex(float64(input[2*i]), float64(input[2*i+1]))
			}
			a, b := make([]float32, 2*n+2), make([]float32, 2*n+2)
			a[0], a[2*n+1], b[0], b[2*n+1] = 1, 2, 3, 4
			v := p.row(input, a[1:2*n+1], b[1:2*n+1])
			want := make([]float32, 2*n)
			for i, z := range ref.apply(work) {
				want[2*i], want[2*i+1] = float32(real(z)), float32(imag(z))
			}
			checkSingle(t, v, want)
			if a[0] != 1 || a[2*n+1] != 2 || b[0] != 3 || b[2*n+1] != 4 {
				t.Fatal("scratch guard overwritten")
			}
		})
	}
}

func TestImage32Range(t *testing.T) {
	data := make([]float32, 48)
	for _, v := range []float32{0, float32(math.Copysign(0, -1)), 1, -1, 0x1p-80, -0x1p-80, math.Nextafter32(0x1p80, 0), 0x1p80, -0x1p80, math.Nextafter32(0x1p-80, 0), math.SmallestNonzeroFloat32, math.MaxFloat32, float32(math.NaN()), float32(math.Inf(-1))} {
		mag := math.Abs(float64(v))
		for i := range data {
			data[i] = v
			if imageSafe32(&data[0], len(data)) != (mag == 0 || mag >= 0x1p-80 && mag < 0x1p80) {
				t.Fatalf("value %v lane %d", v, i)
			}
			data[i] = 0
		}
	}
}

func TestImage32Layout(t *testing.T) {
	for _, c := range []imageCase{{"tile", 3, 256, 128, tensor.F32}, {"mix", 2, 144, 480, tensor.F32}, {"wide", 1, 96, 384, tensor.F32}, {"five", 1, 200, 400, tensor.F32}, {"photo", 1, 480, 640, tensor.F32}, {"video", 1, 720, 1280, tensor.F32}} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			f, inv := c.inputs(t)
			for _, g := range []Geometry{f, inv} {
				src := g.Input.Storage().F32()
				saved := slices.Clone(src)
				for _, norm := range []backend.FFTNorm{backend.FFTBackward, backend.FFTForward, backend.FFTOrtho} {
					g.Norm = norm
					want := make([]float32, g.Output.Numel())
					transform(g, src, want, false)
					got := make([]float32, len(want)+2)
					got[0], got[len(got)-1] = 7, 9
					if !image32(g, src, got[1:len(got)-1], true) {
						t.Fatal("missed image path")
					}
					if got[0] != 7 || got[len(got)-1] != 9 {
						t.Fatal("guard overwritten")
					}
					checkSingle(t, got[1:len(got)-1], want)
					serial := Transform(tensor.CPU(), g, false).Storage().F32()
					if !slices.Equal(serial, got[1:len(got)-1]) {
						t.Fatal("partition changed output")
					}
					if !slices.Equal(saved, src) {
						t.Fatal("input modified")
					}
				}
			}
		})
	}
}

func TestImage32Fallback(t *testing.T) {
	f, inv := (imageCase{"edge", 2, 144, 480, tensor.F32}).inputs(t)
	for _, g := range []Geometry{f, inv} {
		src := g.Input.Storage().F32()
		for _, i := range []int{0, len(src) / 2, len(src) - 1} {
			for _, v := range []float32{math.SmallestNonzeroFloat32, 0x1p95} {
				old := src[i]
				src[i] = v
				want := make([]float32, g.Output.Numel())
				transform(g, src, want, false)
				if !slices.Equal(Transform(tensor.CPU(), g, true).Storage().F32(), want) {
					t.Fatalf("fallback missed at %d inverse %v", i, g.Inverse)
				}
				src[i] = old
			}
		}
	}
}

func TestImage32StructuredInputs(t *testing.T) {
	const h, w = 200, 400
	x := tensor.New(tensor.F32, tensor.Shape{2, h, w})
	g, err := Validate([]*tensor.Tensor{x}, backend.FFT2Attrs{}, false)
	if err != nil {
		t.Fatal(err)
	}
	data := x.Storage().F32()
	for j := range h * w {
		data[j] = 3
		if (j/w+j%w)%2 == 0 {
			data[h*w+j] = 1
		} else {
			data[h*w+j] = -1
		}
	}
	// Exercise both boundary frequencies and a backing slice with an
	// extra element outside the logical input.
	extended := append(slices.Clone(data), float32(math.NaN()))
	got := make([]float32, g.Output.Numel())
	if !image32(g, extended, got, true) {
		t.Fatal("read outside logical input")
	}
	want := make([]float32, len(got))
	want[0] = 3 * h * w
	want[(h+h/2)*(w+2)+w] = h * w
	checkSingle(t, got, want)
	inv, err := Validate([]*tensor.Tensor{Transform(tensor.CPU(), g, true)}, backend.FFT2Attrs{Width: w}, true)
	if err != nil {
		t.Fatal(err)
	}
	checkSingle(t, Transform(tensor.CPU(), inv, true).Storage().F32(), data)
}

func TestImage32Dispatch(t *testing.T) {
	for _, n := range []int{32, 63, 73, 112, 224, 4096} {
		if axis32(n) != nil {
			t.Fatalf("unsupported axis %d accepted", n)
		}
	}
}
