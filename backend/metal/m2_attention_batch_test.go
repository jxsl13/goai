//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
)

func TestM2AttentionBatchMatchesCausalPrefix(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	metal.SetFlashMM(false)
	t.Cleanup(func() { metal.SetFlashMM(true) })
	const heads, kvHeads, width, capacity = 4, 2, 128, 1025
	const dim, kvDim = heads * width, kvHeads * width

	data := func(n int, phase float64) []float32 {
		values := make([]float32, n)
		for i := range values {
			values[i] = float32(math.Sin(float64(i)*.07+phase) * math.Cos(float64(i/23)*.019))
		}
		return values
	}
	q := profileBuffer(t, data(capacity*dim, 0.12))
	k := profileBuffer(t, data(capacity*kvDim, 2))
	v := profileBuffer(t, data(capacity*kvDim, 16.3))
	want := make([]float32, capacity*dim)
	ref := profileBuffer(t, want)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	control, err := metal.NewRecorder()
	check(err)
	defer control.Free()
	// At 1025 keys the ordinary attention kernel handles every row. Each
	// output has the causal prefix for the query at that same position.
	check(control.MHA(q, k, v, ref, capacity, capacity, dim, heads, kvHeads, width, 1, 0, .125))
	check(control.Finish())
	check(ref.DownloadF32(want))

	newRecorder := metal.NewRecorder
	profiling := metal.RecorderProfilingAvailable()
	if profiling {
		newRecorder = func() (*metal.Recorder, error) { return metal.NewProfilingRecorder(8) }
	}
	for _, shape := range [][2]int{{0, 2}, {0, 32}, {0, 127}, {0, 128}, {0, 256}, {127, 1}, {255, 1}, {7, 5}, {32, 63}, {98, 29}, {511, 2}, {993, 31}, {1023, 1}} {
		prefix, queries := shape[0], shape[1]
		t.Run(fmt.Sprintf("%d_%d", prefix, queries), func(t *testing.T) {
			const guard = -1234567
			got := slices.Repeat([]float32{guard}, (queries+1)*dim)
			out := profileBuffer(t, got)
			r, err := newRecorder()
			check(err)
			defer r.Free()
			check(r.MHAAt(q, k, v, out, prefix*dim, queries, prefix+queries, dim, heads, kvHeads, width, 1, 0, .125))
			check(r.Finish())
			if profiling {
				profile, err := r.Profile()
				check(err)
				label := "mha.short128.batch"
				if prefix+queries >= 128 {
					label = "mha.prefill128.tiled"
					if queries == 1 {
						label = "mha.decode128.tiled"
					}
				}
				if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
					return event.Label == label
				}) {
					t.Fatalf("short batch attention missing from %v", profile.Events)
				}
			}
			check(out.DownloadF32(got))
			for i, value := range got[:queries*dim] {
				expected := want[prefix*dim+i]
				if math.Float32bits(value) != math.Float32bits(expected) {
					t.Fatalf("feature %d: got %g, want %g", i, value, expected)
				}
			}
			for _, value := range got[queries*dim:] {
				if value != guard {
					t.Fatal("wrote past the last query")
				}
			}
		})
	}
}
