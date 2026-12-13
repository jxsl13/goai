//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestMetalRelativeAttention128(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	for _, tc := range []struct {
		name                        string
		pos, rows, capacity, window int
	}{
		{"single", 7, 1, 16, 0}, {"split", 268, 3, 300, 0}, {"wrapped", 113, 3, 35, 32},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const heads, kvHeads, width, relativeDim, relativeRows = 4, 2, 128, 16, 19
			const scale = 0.08838834765
			data := func(n, seed int) []float32 {
				out := make([]float32, n)
				for i := range out {
					out[i] = float32((i*73+seed*19+i/127)%173-86) / 128
				}
				return out
			}
			buffer := func(x []float32) *DeviceBuffer {
				t.Helper()
				d, err := NewDeviceBufferF32(x)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(d.Release)
				return d
			}
			q, k, v := data(tc.rows*heads*width, 1), data(tc.capacity*kvHeads*width, 2), data(tc.capacity*kvHeads*width, 3)
			r, b, sink := data(tc.rows*heads*relativeDim, 4), data(relativeRows*relativeDim, 5), data(tc.rows*heads, 6)
			// Make sink mass dominate at least one head and catch omission from the denominator.
			sink[0] = 6
			qb, kb, vb, rb, bb, sb := buffer(q), buffer(k), buffer(v), buffer(r), buffer(b), buffer(sink)
			out := buffer(make([]float32, len(q)))
			kh, err := NewDeviceBufferF16Zeros(len(k))
			if err != nil {
				t.Fatal(err)
			}
			defer kh.Release()
			vh, err := NewDeviceBufferF16Zeros(len(v))
			if err != nil {
				t.Fatal(err)
			}
			defer vh.Release()
			rec, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			m := decodeRecorder{rec}
			if err := m.Copy2DF32ToF16Pair(kb, 0, kvHeads*width, vb, 0, kvHeads*width, kh, 0, kvHeads*width, vh, 0, kvHeads*width, tc.capacity, kvHeads*width); err != nil {
				t.Fatal(err)
			}
			if err := rec.Barrier(); err != nil {
				t.Fatal(err)
			}
			if err := m.MHARelative128(qb, rb, kh, vh, bb, sb, out, heads, kvHeads, relativeDim, relativeRows, tc.pos, tc.rows, tc.capacity, tc.window, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(q))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for row := range tc.rows {
				pos, first := tc.pos+row, 0
				if tc.window != 0 {
					first = max(0, pos+1-tc.window)
				}
				for h := range heads {
					head := row*heads + h
					query := q[head*width:][:width]
					rel := r[head*relativeDim:][:relativeDim]
					mass := math.Exp(float64(sink[head]))
					var expected [width]float64
					for key := first; key <= pos; key++ {
						off := (key%tc.capacity*kvHeads + h/(heads/kvHeads)) * width
						var score float64
						for i, x := range query {
							score += float64(x) * float64(k[off+i])
						}
						score *= scale
						if distance := pos - key; distance < relativeRows {
							for i, x := range rel {
								score += float64(x) * float64(b[distance*relativeDim+i])
							}
						}
						weight := math.Exp(score)
						mass += weight
						for i := range expected {
							expected[i] += weight * float64(v[off+i])
						}
					}
					for i, want := range expected {
						want /= mass
						if actual := float64(got[head*width+i]); !(math.Abs(actual-want) <= 2e-6) {
							t.Fatalf("row %d head %d feature %d: Metal=%g CPU=%g", row, h, i, actual, want)
						}
					}
				}
			}
		})
	}
}
