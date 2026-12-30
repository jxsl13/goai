package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func BenchmarkUnscaleInto(b *testing.B) {
	const n = 1 << 20
	x := tensor.New(tensor.F32, tensor.Shape{1024, 1024})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(i%251-125) / 257
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		b.Run(dt.String(), func(b *testing.B) {
			g := x.Cast(dt).Storage().U16()
			dst := make([]float32, n)
			b.ReportAllocs()
			for b.Loop() {
				if unscaleHalfGradients(dst, g, dt, 1.0/65536) {
					b.Fatal("unexpected overflow")
				}
			}
		})
	}
}

// Exercise every finite half word without exceptional inputs masking a
// rounding error via replay. Include offset views and a partial last vector.
func TestUnscaleHalfFiniteWords(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			x := tensor.New(dt, tensor.Shape{65536 + 18})
			words := x.Storage().U16()
			for i := range words {
				words[i] = uint16(i)
				if v := x.AtF64(i); math.IsNaN(v) || math.IsInf(v, 0) {
					words[i] = 0
				}
			}
			for _, inv := range []float64{1.0 / 65536, 1.0 / 7, -0.75, math.MaxFloat32, math.SmallestNonzeroFloat32, math.Copysign(0, -1)} {
				dst := make([]float32, len(words))
				dst[0] = 123
				if unscaleHalfGradients(dst[1:], words[1:], dt, inv) {
					t.Fatalf("finite product triggered overflow for %g", inv)
				}
				if dst[0] != 123 {
					t.Fatal("overwrote destination guard")
				}
				for i := 1; i < len(words); i++ {
					want := float32(x.AtF64(i) * inv)
					if math.Float32bits(dst[i]) != math.Float32bits(want) {
						t.Fatalf("word %04x, inv %g: got %08x want %08x", words[i], inv, math.Float32bits(dst[i]), math.Float32bits(want))
					}
				}
			}
		})
	}
}

func TestUnscaleHalfReplay(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, at := range []int{0, 7, 8, 15, 16, 63, 64, 78} {
			for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
				x := tensor.Ones(dt, tensor.Shape{79})
				x.SetF64(v, at)
				dst := make([]float32, x.Numel())
				if !unscaleHalfGradients(dst, x.Storage().U16(), dt, 1.0/65536) {
					t.Fatalf("%v missed nonfinite value at %d", dt, at)
				}
				for i, got := range dst {
					want := float32(x.AtF64(i) / 65536)
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("%v at %d: got %08x want %08x", dt, i, math.Float32bits(got), math.Float32bits(want))
					}
				}
			}
		}
	}
}
