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
	"github.com/jxsl13/goai/format/gguf"
)

func TestShortPrefillMatchesExpandedWeights(t *testing.T) {
	device := metal.DeviceName()
	if !strings.HasPrefix(device, "Apple M2") {
		t.Skip("requires an M2 GPU")
	}
	requireMetalProfile(t)

	const k, n, referenceRows = 768, 520, 40
	input := make([]float32, referenceRows*k)
	for i := range input {
		input[i] = float32(math.Sin(float64(i)*0.07)) / 1024
	}
	x := profileBuffer(t, input)
	for _, tc := range []struct {
		qt    gguf.QuantType
		raw   []byte
		label string
	}{
		{gguf.Q4_K, syntheticQ4K(n, k), "qmatmul.short.q4_k"},
		{gguf.Q6_K, syntheticQ6K(n, k), "qmatmul.short.q6_k"},
	} {
		t.Run(tc.label, func(t *testing.T) {
			weight, err := (metal.Backend{}).UploadQuant(tc.raw, uint32(tc.qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = weight.Close() })
			project := func(t *testing.T, m int, wantShort bool) []float32 {
				t.Helper()
				const guard = -1234567
				y := make([]float32, m*n+n)
				for i := range y {
					y[i] = guard
				}
				out := profileBuffer(t, y)
				rec, err := metal.NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResident(x, weight.(*metal.ResidentQWeight), out, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				short := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label })
				if short != wantShort {
					t.Fatalf("M=%d short projection=%t, want %t (events %v)", m, short, wantShort, profile.Events)
				}
				if err := out.DownloadF32(y); err != nil {
					t.Fatal(err)
				}
				for j, v := range y[m*n:] {
					if v != guard {
						t.Fatalf("wrote past the last token at offset %d", j)
					}
				}
				return y[:m*n]
			}
			// A longer batch runs the expanded-weight MPS path on the same input rows.
			want := project(t, referenceRows, false)
			for _, m := range []int{8, 9, 15, 16, 17, 23, 24, 25, 31, 32} {
				t.Run(fmt.Sprint(m), func(t *testing.T) {
					got := project(t, m, true)
					for i, v := range got {
						if v != want[i] {
							t.Fatalf("token %d output %d = %g, expanded weight gives %g", i/n, i%n, v, want[i])
						}
					}
				})
			}
		})
	}
}
