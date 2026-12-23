//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"testing"
)

func TestMetalF16KVSinkAttention(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const heads, kvHeads, dim, sq, sk = 4, 2, 64, 5, 283
	const scale = 0.125
	for _, window := range []int{0, 128, 1} {
		t.Run(fmt.Sprint(window), func(t *testing.T) {
			data := func(n, seed int) []float32 {
				x := make([]float32, n)
				for i := range x {
					// Dyadic values in range survive storage as binary16.
					x[i] = float32((i*73+seed*19+i/127)%173-86) / 128
				}
				return x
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
			cache := func(n int) *DeviceBuffer {
				t.Helper()
				d, err := NewDeviceBufferF16Zeros(n)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(d.Release)
				return d
			}
			q, k, v := data(sq*heads*dim, 1), data(sk*kvHeads*dim, 2), data(sk*kvHeads*dim, 3)
			sinks := []float32{8, -8, 2, -1.5}
			qb, kb, vb := buffer(q), buffer(k), buffer(v)
			kh, vh := cache(len(k)), cache(len(v))
			out := buffer(make([]float32, len(q)))
			rec, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(rec.Free)
			m := decodeRecorder{rec}
			if err := m.Copy2DF32ToF16Pair(kb, 0, kvHeads*dim, vb, 0, kvHeads*dim,
				kh, 0, kvHeads*dim, vh, 0, kvHeads*dim, sk, kvHeads*dim); err != nil {
				t.Fatal(err)
			}
			if err := rec.Barrier(); err != nil {
				t.Fatal(err)
			}
			if err := m.MHAWithSinksF16KV(qb, kh, vh, buffer(sinks), out, sq, sk, heads, kvHeads, dim, window, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(q))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for row := range sq {
				end := sk - sq + row + 1
				start := 0
				if window > 0 {
					start = max(0, end-window)
				}
				for h, sink := range sinks {
					at := (row*heads + h) * dim
					total := math.Exp(float64(sink))
					var want [dim]float64
					for j := start; j < end; j++ {
						kvAt := (j*kvHeads + h/(heads/kvHeads)) * dim
						var sum float64
						for d, x := range q[at:][:dim] {
							sum += float64(x) * float64(k[kvAt+d])
						}
						weight := math.Exp(sum * scale)
						total += weight
						for d, x := range v[kvAt:][:dim] {
							want[d] += weight * float64(x)
						}
					}
					for d, sum := range want {
						expected := sum / total
						if delta := math.Abs(float64(got[at+d]) - expected); !(delta < 3e-6) {
							t.Fatalf("row=%d head=%d feature=%d got=%g want=%g", row, h, d, got[at+d], expected)
						}
					}
				}
			}
		})
	}
}
