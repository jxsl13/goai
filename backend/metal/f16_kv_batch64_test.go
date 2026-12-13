//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
)

func TestF16KVCachedVerification64(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)

	const heads, kvHeads, width, maxKeys = 32, 4, 64, 4096
	const dim, kvDim = heads * width, kvHeads * width
	data := func(n int, phase float64) []float32 {
		values := make([]float32, n)
		for i := range values {
			values[i] = float32(math.Sin(float64(i)*.07+phase) * math.Cos(float64(i/23)*.019))
		}
		return values
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}

	key, err := metal.NewDeviceBufferF16Zeros(maxKeys * kvDim)
	check(err)
	t.Cleanup(key.Release)
	value, err := metal.NewDeviceBufferF16Zeros(maxKeys * kvDim)
	check(err)
	t.Cleanup(value.Release)
	pack, err := metal.NewRecorder()
	check(err)
	defer pack.Free()
	check(pack.CopyF32ToF16(profileBuffer(t, data(maxKeys*kvDim, 2)), 0, key, 0, maxKeys*kvDim))
	check(pack.CopyF32ToF16(profileBuffer(t, data(maxKeys*kvDim, 3)), 0, value, 0, maxKeys*kvDim))
	check(pack.Finish())

	for _, shape := range [][2]int{{2, 128}, {8, 136}, {16, maxKeys}} {
		rows, keys := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", rows, keys), func(t *testing.T) {
			queries := data(1+rows*dim, .2)
			offset := profileBuffer(t, queries)
			contiguous := profileBuffer(t, queries[1:])
			want := make([]float32, rows*dim)

			control, err := metal.NewRecorder()
			check(err)
			defer control.Free()
			outputs := make([]*metal.DeviceBuffer, rows)
			for row := range rows {
				outputs[row] = profileBuffer(t, make([]float32, dim))
				// Trim the visible prefix explicitly. Unmasked single-row
				// attention then runs the ordinary reduction on exactly those keys.
				check(control.MHAF16KVAt(offset, key, value, outputs[row], 1+row*dim,
					1, keys-rows+row+1, dim, heads, kvHeads, width, 0, 0, .125))
			}
			check(control.Finish())
			for row, output := range outputs {
				check(output.DownloadF32(want[row*dim:][:dim]))
			}

			for _, fast := range []bool{false, true} {
				const sentinel = -1234567
				got := slices.Repeat([]float32{sentinel}, (rows+1)*dim)
				out := profileBuffer(t, got)
				rec, err := metal.NewProfilingRecorder(8)
				check(err)
				if fast {
					check(rec.FastCachedAttentionF16KV(contiguous, key, value, out, rows, keys, heads, kvHeads, 64, .125))
				} else {
					check(rec.MHAF16KVAt(offset, key, value, out, 1, rows, keys, dim, heads, kvHeads, width, 1, 0, .125))
				}
				check(rec.Finish())
				profile, err := rec.Profile()
				rec.Free()
				check(err)
				label := "mha.f16kv.batch.tiled"
				if fast {
					label = "mha.f16kv.batch.compact"
				}
				if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
					return event.Label == label
				}) {
					t.Fatalf("expected %s, got %v", label, profile.Events)
				}
				check(out.DownloadF32(got))
				for i, expected := range want {
					if !fast && math.Float32bits(got[i]) != math.Float32bits(expected) {
						t.Fatalf("feature %d: got %g, expected identical %g", i, got[i], expected)
					}
					if delta := math.Abs(float64(got[i]) - float64(expected)); !(delta < 2e-6) {
						t.Fatalf("feature %d: got %g, expected %g", i, got[i], expected)
					}
				}
				for i, v := range got[len(want):] {
					if v != sentinel {
						t.Fatalf("wrote past the last query at %d", i)
					}
				}
			}
		})
	}
}
