//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
)

func TestM2WideCachedAttentionF16KV(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	t.Cleanup(func() { metal.SetFlashMM(true) })
	for _, tc := range []struct{ dk, queries, keys, heads, kvHeads int }{
		{128, 67, 349, 12, 4},
		{128, 83, 417, 8, 2},
		{128, 67, 4351, 8, 2},
		{256, 73, 407, 8, 4},
		{256, 67, 8291, 16, 4},
	} {
		t.Run(fmt.Sprintf("%d_%dx%d_gqa%d", tc.dk, tc.queries, tc.keys, tc.heads/tc.kvHeads), func(t *testing.T) {
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			width, kvWidth := tc.heads*tc.dk, tc.kvHeads*tc.dk
			samples := func(n int, phase float64, scale float32) []float32 {
				data := make([]float32, n)
				for i := range data {
					data[i] = scale * float32(math.Sin(float64(i)*.07+phase)*math.Cos(float64(i/23)*.019))
				}
				return data
			}
			q := profileBuffer(t, samples(tc.queries*width, .12, 1))
			kf := profileBuffer(t, samples(tc.keys*kvWidth, 2, 1.2))
			vf := profileBuffer(t, samples(tc.keys*kvWidth, 16.3, 1))
			k, err := metal.NewDeviceBufferF16Zeros(tc.keys * kvWidth)
			check(err)
			defer k.Release()
			v, err := metal.NewDeviceBufferF16Zeros(tc.keys * kvWidth)
			check(err)
			defer v.Release()
			prep, err := metal.NewRecorder()
			check(err)
			defer prep.Free()
			check(prep.CopyF32ToF16(kf, 0, k, 0, tc.keys*kvWidth))
			check(prep.CopyF32ToF16(vf, 0, v, 0, tc.keys*kvWidth))
			check(prep.Finish())
			want, got := make([]float32, tc.queries*width), make([]float32, tc.queries*width)
			ref, fast := profileBuffer(t, want), profileBuffer(t, got)
			scale := float32(1 / math.Sqrt(float64(tc.dk)))
			metal.SetFlashMM(false)
			ordinary, err := metal.NewRecorder()
			check(err)
			defer ordinary.Free()
			check(ordinary.MHAF16KV(q, k, v, ref, tc.queries, tc.keys, width, tc.heads, tc.kvHeads, tc.dk, 1, 0, scale))
			check(ordinary.Finish())
			check(ref.DownloadF32(want))
			metal.SetFlashMM(true)
			profile := metal.RecorderProfilingAvailable()
			newRecorder := metal.NewRecorder
			if profile {
				newRecorder = func() (*metal.Recorder, error) { return metal.NewProfilingRecorder(8) }
			}
			tiled, err := newRecorder()
			check(err)
			defer tiled.Free()
			check(tiled.FastCachedAttentionF16KV(q, k, v, fast, tc.queries, tc.keys, tc.heads, tc.kvHeads, tc.dk, scale))
			check(tiled.Finish())
			if profile {
				trace, err := tiled.Profile()
				check(err)
				used := false
				for _, event := range trace.Events {
					used = used || event.Label == "mha.f16kv.cached_wide"
				}
				if !used {
					t.Fatalf("wide cached path was not recorded: %v", trace.Events)
				}
			}
			check(fast.DownloadF32(got))
			for i, x := range got {
				if !(math.Abs(float64(x-want[i])) <= 2e-5) {
					t.Fatalf("output %d: got %.9g, want %.9g", i, x, want[i])
				}
			}
		})
	}
}
