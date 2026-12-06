//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestShortDecodeMatchesFinalQuery(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	for _, heads := range [][2]int{{4, 1}, {8, 8}, {32, 4}} {
		for _, layout := range []struct {
			width int
			half  bool
		}{{64, false}, {64, true}, {128, false}} {
			dk, half := layout.width, layout.half
			t.Run(fmt.Sprintf("%d_%d/width_%d/half_%t", heads[0], heads[1], dk, half), func(t *testing.T) {
				capacity := 127
				if dk == 128 {
					capacity = 8193
				}
				dm, kvDim := heads[0]*dk, heads[1]*dk
				data := func(n int, offset float64) []float32 {
					x := make([]float32, n)
					for i := range x {
						x[i] = float32(math.Sin(float64(i)*.07+offset) * math.Cos(float64(i/23)*.019))
					}
					return x
				}
				q := profileBuffer(t, data(2*dm, 0.12))
				k, v := profileBuffer(t, data(capacity*kvDim, 2)), profileBuffer(t, data(capacity*kvDim, 16.3))
				check := func(err error) {
					t.Helper()
					if err != nil {
						t.Fatal(err)
					}
				}
				if half {
					toHalf := func(b *metal.DeviceBuffer) *metal.DeviceBuffer {
						t.Helper()
						dst, err := metal.NewDeviceBufferF16Zeros(capacity * kvDim)
						check(err)
						t.Cleanup(dst.Release)
						r, err := metal.NewRecorder()
						check(err)
						defer r.Free()
						check(r.CopyF32ToF16(b, 0, dst, 0, capacity*kvDim))
						check(r.Finish())
						return dst
					}
					k, v = toHalf(k), toHalf(v)
				}
				const guard = -1234567
				got, want := make([]float32, 2*dm), make([]float32, 2*dm)
				for i := range got {
					got[i] = guard
				}
				o, ref := profileBuffer(t, got), profileBuffer(t, want)
				lengths := []int{1, 2, 7, 15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 126, 127}
				if dk == 128 {
					lengths = append(lengths, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 6145, 8192, 8193)
				}
				for _, length := range lengths {
					profileRoute := (length == 127 || length == 128 || length == 1024 || length >= 4096) && metal.RecorderProfilingAvailable()
					newRecorder := metal.NewRecorder
					if profileRoute {
						newRecorder = func() (*metal.Recorder, error) { return metal.NewProfilingRecorder(8) }
					}
					r, err := newRecorder()
					check(err)
					mha := r.MHAAt
					if half {
						mha = r.MHAF16KVAt
					}
					// The last row of the two-query kernel sees exactly the same
					// keys and uses the established lane-wise reduction.
					check(mha(q, k, v, ref, 0, 2, length, dm, heads[0], heads[1], dk, 1, 0, .125))
					check(mha(q, k, v, o, dm, 1, length, dm, heads[0], heads[1], dk, 1, 0, .125))
					check(r.Finish())
					if profileRoute {
						profile, err := r.Profile()
						check(err)
						label := "mha.short"
						switch {
						case half:
							label = "mha.f16kv.short"
						case dk == 128 && length > 4096:
							label = "mha.decode128.streamed"
						case dk == 128 && length >= 128:
							label = "mha.decode128.tiled"
						case dk == 128:
							label = "mha.short128"
						}
						gotRoute := false
						for _, event := range profile.Events {
							gotRoute = gotRoute || event.Label == label
						}
						wantRoute := length < 128 || dk == 128
						if gotRoute != wantRoute {
							r.Free()
							t.Fatalf("%d keys: %s route = %t, labels = %v", length, label, gotRoute, profile.Events)
						}
					}
					r.Free()
					check(ref.DownloadF32(want))
					check(o.DownloadF32(got))
					for i, value := range got[:dm] {
						if math.Float32bits(value) != math.Float32bits(want[dm+i]) {
							t.Fatalf("%d keys, feature %d: got %g, want %g", length, i, value, want[dm+i])
						}
					}
					for _, value := range got[dm:] {
						if value != guard {
							t.Fatalf("wrote past the last query at %d keys", length)
						}
					}
				}
			})
		}
	}
}
