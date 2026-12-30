package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkAMPStorage uses real half weights and scaled half gradients.
// All phases reuse input storage. Unscale and Clip produce fresh outputs.
func BenchmarkAMPStorage(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		b.Run(dt.String(), func(b *testing.B) {
			x := tensor.New(tensor.F32, tensor.Shape{1024, 1024})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%251-125) / 257
			}
			w := x.Cast(dt)
			mp := nn.NewMixedPrecision([]*tensor.Tensor{w}, dt)
			m := mp.Masters[0]
			copy(m.Storage().F32(), x.Storage().F32())
			sim := nn.NewMixedPrecision([]*tensor.Tensor{x}, dt)
			copy(sim.Masters[0].Storage().F32(), m.Storage().F32())
			grad := func(*tensor.Tensor) *tensor.Tensor { return w }
			b.Run("Sync", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					mp.Sync()
				}
			})
			b.Run("SimulatedSync", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					sim.Sync()
				}
			})
			b.Run("Unscale", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					var found bool
					out := mp.UnscaleGrads(grad, 65536, &found)(m)
					if found || out == nil {
						b.Fatal("unexpected gradient")
					}
				}
			})
			b.Run("Clip", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					clipped, norm := nn.ClipGradNorm(mp.Compute, grad, 1)
					if norm <= 1 || clipped(w) == nil {
						b.Fatal("expected clipping")
					}
				}
			})
			b.Run("AdamW", func(b *testing.B) {
				g := w.Contiguous().Cast(dt)
				opt := nn.NewAdamWF32(mp.Masters, 0.0001, 0.01)
				b.ReportAllocs()
				for b.Loop() {
					var found bool
					u := mp.UnscaleGrads(func(*tensor.Tensor) *tensor.Tensor { return g }, 65536, &found)(m)
					if found {
						b.Fatal("unexpected overflow")
					}
					if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return u }); err != nil {
						b.Fatal(err)
					}
					mp.Sync()
				}
			})
		})
	}
}
