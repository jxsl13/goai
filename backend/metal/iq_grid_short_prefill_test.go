//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Prompt batches from 32 to 255 rows decode the IQ1, IQ2 and IQ3 grid
// formats inside the short prefill kernel rather than expanding the matrix to
// binary16 first. The kernel rounds each decoded weight and activation to
// binary16 and accumulates in float32, so it must match a CPU product of the
// same rounded values up to the order of accumulation. Smaller batches keep
// the exact single-precision kernels and match unrounded values.
func TestIQGridShortPrefill(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	for _, tc := range []struct {
		qt        gguf.QuantType
		synthetic func(n, k, seed int) []byte
		upload    func(weight []byte, n, k int) (*metal.ResidentQWeight, error)
	}{
		{gguf.IQ2_XXS, syntheticIQ2XXS, metal.UploadQWeightIQ2_XXS},
		{gguf.IQ2_XS, syntheticIQ2XS, metal.UploadQWeightIQ2_XS},
		{gguf.IQ2_S, syntheticIQ2S, metal.UploadQWeightIQ2_S},
		{gguf.IQ3_XXS, syntheticIQ3XXS, metal.UploadQWeightIQ3_XXS},
		{gguf.IQ3_S, syntheticIQ3S, metal.UploadQWeightIQ3_S},
		{gguf.IQ1_S, syntheticIQ1S, metal.UploadQWeightIQ1_S},
		{gguf.IQ1_M, syntheticIQ1M, metal.UploadQWeightIQ1_M},
	} {
		metal.SetWeightCacheGB(0)
		for _, n := range []int{512, 1024, 2048, 4096} {
			testIQGridShortPrefill(t, tc.qt, tc.synthetic, tc.upload, 2048, n, 0)
		}
		for _, cache := range []int{0, 4} {
			metal.SetWeightCacheGB(float64(cache))
			for _, shape := range []struct{ k, n int }{{2048, 520}, {1024, 1036}} {
				testIQGridShortPrefill(t, tc.qt, tc.synthetic, tc.upload, shape.k, shape.n, cache)
			}
		}
	}
	metal.SetWeightCacheGB(4)
}

func testIQGridShortPrefill(t *testing.T, qt gguf.QuantType, synthetic func(n, k, seed int) []byte,
	upload func([]byte, int, int) (*metal.ResidentQWeight, error), k, n, cache int) {
	t.Helper()
	const exactRows = 32
	rows := 214
	sizes := []int{2, 17, 48, 64, 100, rows}
	// Probe the FP32 row thresholds and each partially populated tile.
	batchFrom := exactRows
	if n%32 == 0 && k >= 2048 {
		rows = exactRows
		sizes = []int{2, 3, 4, 5, 7, 8, 9, 16, 17, 24, 25, 31, 32}
		switch {
		case n < 1024:
			batchFrom = 8
		case n < 2048:
			batchFrom = 5
		default:
			batchFrom = 3
		}
	}
	raw := synthetic(n, k, 53)
	decoded, err := gguf.Dequantize(raw, qt, n*k)
	if err != nil {
		t.Fatal(err)
	}
	exactW := decoded.Storage().F32()
	w := make([]float32, n*k)
	tensor.RoundToHalfF32(w, exactW, tensor.F16)
	input := make([]float32, rows*k)
	for i := range input {
		input[i] = float32(math.Sin(float64(i)*0.07)) / 4
	}
	a := make([]float32, len(input))
	tensor.RoundToHalfF32(a, input, tensor.F16)
	product := func(x, w []float32, rows int) []float64 {
		out := make([]float64, rows*n)
		for r := range rows {
			for c := range n {
				var sum float64
				for i, v := range x[r*k : (r+1)*k] {
					sum += float64(v) * float64(w[c*k+i])
				}
				out[r*n+c] = sum
			}
		}
		return out
	}
	rounded, exact := product(a, w, rows), product(input, exactW, exactRows)

	weight, err := upload(raw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	x, err := metal.NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	for _, m := range sizes {
		t.Run(fmt.Sprintf("%v/cache%d/K%d_N%d_M%d", qt, cache, k, n, m), func(t *testing.T) {
			const guard = -12345
			got := make([]float32, (m+1)*n)
			for i := range got {
				got[i] = guard
			}
			out, err := metal.NewDeviceBufferF32(got)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			rec, err := metal.NewProfilingRecorder(32)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.QMatMulResident(x, weight, out, m); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			profile, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			has := func(label string) bool {
				return slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == label })
			}
			short, expanded := has("qmatmul.short.iq.grid"), has("dequant.iq.grid.f16")
			small := m < exactRows
			if has("qmatmul.iq.grid.batch") != (small && m >= batchFrom) {
				t.Fatalf("unexpected grid batch dispatch: %v", profile.Events)
			}
			if short == small || expanded {
				t.Fatalf("short kernel %t, expansion %t; events %v", short, expanded, profile.Events)
			}
			want := rounded
			if small {
				want = exact
			}
			for row := range m {
				scale := 1.0
				for _, v := range want[row*n:][:n] {
					scale = max(scale, math.Abs(v))
				}
				for col, v := range got[row*n:][:n] {
					if d := math.Abs(float64(v) - want[row*n+col]); !(d <= 2e-5*scale) {
						t.Fatalf("row %d column %d: got %g, want %g (row scale %g)", row, col, v, want[row*n+col], scale)
					}
				}
			}
			for _, v := range got[m*n:] {
				if v != guard {
					t.Fatal("wrote past the last row")
				}
			}
		})
	}
}
