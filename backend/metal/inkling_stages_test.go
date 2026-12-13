//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestMetalInklingStages(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	newBuffer := func(t *testing.T, data []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	record := func(t *testing.T, fn func(decodeRecorder) error) {
		t.Helper()
		r, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		if err := fn(decodeRecorder{r}); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
	}
	check := func(t *testing.T, b *DeviceBuffer, want []float32) {
		t.Helper()
		got := make([]float32, len(want))
		if err := b.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			if !(math.Abs(float64(v-got[i])) <= 2e-6*max(1, math.Abs(float64(v)))) {
				t.Fatalf("feature %d: Metal=%g CPU=%g", i, got[i], v)
			}
		}
	}
	t.Run("mix", func(t *testing.T) {
		current := []float32{2, -1, 1, -2, 3}
		bank := []float32{1, 1, -1, 1, -1, -1, 1, 1, -1, 1}
		queries := []float32{1, 0, 2, 1, -2, -3, 1, 1, 0, 2}
		out := newBuffer(t, make([]float32, 10))
		x, previous, qs := newBuffer(t, current), newBuffer(t, bank), newBuffer(t, queries)
		record(t, func(r decodeRecorder) error { return r.InklingDepthMix(x, previous, qs, out, len(current), 2, 2) })
		var energy float64
		for _, v := range current {
			energy += float64(v * v)
		}
		unit := 1 / math.Sqrt(energy/5+1e-6)
		states := [][]float32{bank[:5], bank[5:], make([]float32, 5)}
		for i, x := range current {
			states[2][i] = float32(float64(x) * unit)
		}
		want := make([]float32, 10)
		for row := range 2 {
			var mass float64
			for _, state := range states {
				var score float64
				for i, v := range state {
					score += float64(v) * float64(queries[row*5+i])
				}
				w := math.Exp(score / math.Sqrt(5))
				mass += w
				for i, v := range state {
					want[row*5+i] += float32(w * float64(v))
				}
			}
			for i := range 5 {
				want[row*5+i] /= float32(mass)
			}
		}
		check(t, out, want)
	})
	t.Run("clip and unit norm", func(t *testing.T) {
		v := []float32{3, 4, 0, 0, 1, 2}
		weights := []float32{2, -1, 0.5, 1, 1, 2}
		x, g := newBuffer(t, v), newBuffer(t, weights)
		for _, clip := range []float32{2, 0} {
			if err := x.UploadF32(v); err != nil {
				t.Fatal(err)
			}
			var gain *DeviceBuffer
			want := append([]float32(nil), v...)
			if clip > 0 {
				gain = g
				for j := range want {
					want[j] *= weights[j]
				}
			}
			record(t, func(r decodeRecorder) error {
				if gain == nil {
					return r.InklingHeadTransform(x, nil, 2, 3, clip, 0.01, 1.1)
				}
				return r.InklingHeadTransform(x, gain, 2, 3, clip, 0.01, 1.1)
			})
			for head := range 2 {
				part := want[head*3:][:3]
				energy := float64(part[0]*part[0] + part[1]*part[1] + part[2]*part[2])
				factor := 1.1 / math.Sqrt(energy/3+0.01)
				if clip > 0 {
					factor = 1.1 * min(1, float64(clip)/math.Sqrt(energy))
				}
				for j := range part {
					part[j] *= float32(factor)
				}
			}
			check(t, x, want)
		}
	})
	t.Run("convolution ring and control", func(t *testing.T) {
		state := newBuffer(t, make([]float32, 4))
		filters := newBuffer(t, []float32{2, 3, 5, 2, 3, 5})
		delta := newBuffer(t, []float32{7, 11, 13})
		x, out := newBuffer(t, make([]float32, 2)), newBuffer(t, make([]float32, 2))
		for pos := range 5 {
			v := float32(pos + 1)
			if err := x.UploadF32([]float32{v, -v}); err != nil {
				t.Fatal(err)
			}
			record(t, func(r decodeRecorder) error { return r.InklingConvolution(x, filters, delta, state, out, 2, 3, 1, pos) })
			if pos >= 2 {
				want := (13*v + 14*(v-1) + 15*(v-2)) / float32(math.Sqrt(7))
				check(t, out, []float32{want, -want})
			}
		}
		check(t, state, []float32{5, -5, 4, -4})
		cur, msg, gain, forget := newBuffer(t, []float32{3, -2}), newBuffer(t, []float32{2, 5}), newBuffer(t, []float32{0.25, -0.5}), newBuffer(t, []float32{-0.5, 0.25})
		record(t, func(r decodeRecorder) error { return r.InklingControl(cur, msg, gain, forget, 2) })
		check(t, cur, []float32{float32(3 - 3*math.Tanh(-0.5) + 2*math.Tanh(0.25)), float32(-2 + 2*math.Tanh(0.25) + 5*math.Tanh(-0.5))})
	})
}
