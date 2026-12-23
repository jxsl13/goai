//go:build darwin && cgo

package metal_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Expert i writes the same positive activation to channel i only. This
// makes the selected IDs and their relative weights observable together.
func routeBank64(t *testing.T, hidden int) gpudecode.Weight {
	t.Helper()
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const dim, count = 256, 64
	quantize := func(rows, cols int, qt gguf.QuantType) []byte {
		t.Helper()
		values := make([]float32, rows*cols)
		for i := range rows {
			values[i*cols] = 1
		}
		data, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{rows, cols}, values), qt)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	gate := quantize(hidden, dim, gguf.Q4_K)
	row := quantize(1, hidden, gguf.Q8_0)
	experts := make([]gpudecode.MoEExpert, count)
	for i := range experts {
		down := make([]byte, dim*len(row))
		copy(down[i*len(row):], row)
		experts[i] = gpudecode.MoEExpert{Gate: gate, Up: gate, Down: down}
	}
	dev := metal.Backend{}
	bank, err := dev.UploadDecodeMoEExperts(experts, dim, hidden, uint32(gguf.Q4_K), uint32(gguf.Q8_0))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = bank.Close() })
	return bank
}

func TestMetalRoute64Experts(t *testing.T) {
	const dim, count = 256, 64
	dev := metal.Backend{}
	bank := routeBank64(t, 32)
	x := make([]float32, dim)
	x[0] = 1
	scores := make([]float32, count)
	// Both candidates in lanes 0 and 31 win before the tie at zero.
	scores[63], scores[31], scores[0], scores[32] = 4, 3, 2, 2
	scores[1] = float32(math.NaN())
	ranked := []int{63, 31, 0, 32, 2, 3, 4, 5, 6}
	input, logits := profileBuffer(t, x), profileBuffer(t, scores)
	for _, k := range []int{1, 2, 3, 6, 8, 9} {
		result := make([]float32, dim)
		out := profileBuffer(t, result)
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		err = rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, 1, k, false, false, 1)
		if err == nil {
			err = rec.Finish()
		}
		rec.Free()
		if err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(result); err != nil {
			t.Fatal(err)
		}
		if !(result[63] > 0) {
			t.Fatalf("top %d: missing best expert", k)
		}
		want := make([]float64, dim)
		for _, id := range ranked[:k] {
			want[id] = math.Exp(float64(scores[id] - scores[63]))
		}
		for i, v := range result {
			if got := float64(v / result[63]); !(math.Abs(got-want[i]) <= 1e-6) {
				t.Fatalf("top %d expert %d: relative weight %g, want %g", k, i, got, want[i])
			}
		}
	}
}

// Compare grouped routing against indexed dispatches with the same weights.
// Eight routes per row fill the lane masks at 512 rows. The next row
// exercises both the uncached suffix and a partially filled final lane.
func TestMetalGroupedRouteRanges(t *testing.T) {
	const dim, experts, topK = 256, 64, 8
	bank := routeBank64(t, 64)
	for _, rows := range []int{65, 512, 513, 1025} {
		x := make([]float32, rows*dim)
		scores := make([]float32, rows*experts)
		for row := range rows {
			x[row*dim] = float32(1+row%31) / 32
			// One hot expert and rotating sparse choices exercise empty lanes
			// and multiple matches in a single mask.
			scores[row*experts] = topK
			for j := 1; j < topK; j++ {
				scores[row*experts+1+(row*13+j)%61] = float32(topK - j)
			}
		}
		checkGroupedExperts(t, bank, x, scores, rows, topK, 1e-5, "moe.group")
	}
}

// Batches below 32 rows use the indexed path regardless of routing density.
func checkGroupedExperts(t *testing.T, bank gpudecode.Weight, x, scores []float32, rows, topK int, tolerance float64, label string) {
	t.Helper()
	dev := metal.Backend{}
	dim, experts := len(x)/rows, len(scores)/rows
	run := func(start, end int) []float32 {
		t.Helper()
		input := profileBuffer(t, x[start*dim:end*dim])
		logits := profileBuffer(t, scores[start*experts:end*experts])
		result := make([]float32, (end-start)*dim)
		out := profileBuffer(t, result)
		var rec gpudecode.Recorder
		var profile backend.RecorderProfile
		var err error
		trace := end-start == rows && metal.RecorderProfilingAvailable()
		if trace {
			rec, err = dev.NewDecodeProfilingRecorder(32, &profile)
		} else {
			rec, err = dev.NewDecodeRecorder()
		}
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		if err := rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, end-start, topK, false, false, 1); err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		if trace && !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == label }) {
			t.Fatalf("expected %s dispatch", label)
		}
		if err := out.DownloadF32(result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	got := run(0, rows)
	for start := 0; start < rows; start += 31 {
		for i, want := range run(start, min(rows, start+31)) {
			idx := start*dim + i
			if !(math.Abs(float64(got[idx]-want)) <= tolerance*(1+math.Abs(float64(want)))) {
				t.Fatalf("%d rows, row %d channel %d: grouped %g, indexed %g", rows, idx/dim, idx%dim, got[idx], want)
			}
		}
	}
}

func TestMetalSelectedExpertRows(t *testing.T) {
	const dim, experts, topK = 256, 64, 8
	bank := routeBank64(t, 64)
	dev := metal.Backend{}
	for _, tc := range []struct {
		rows     int
		selected []int
	}{
		{31, []int{29, 30}}, // indexed
		{128, []int{127}},   // grouped even for a single output
		{128, []int{0, 1, 64, 126, 127}},
	} {
		x := make([]float32, tc.rows*dim)
		scores := make([]float32, tc.rows*experts)
		initial := make([]float32, len(x))
		for row := range tc.rows {
			x[row*dim] = float32(row+1) / 128
			scores[row*experts+row%experts] = 4
			initial[row*dim] = float32(row % 7)
		}
		input, logits := profileBuffer(t, x), profileBuffer(t, scores)
		run := func(selected []int) []float32 {
			t.Helper()
			out := profileBuffer(t, initial)
			rec, err := dev.NewDecodeRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if selected == nil {
				err = rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, tc.rows, topK, false, false, 1)
			} else {
				partial := rec.(interface {
					MoEAddSelected(x, logits, residual, bias gpudecode.Buffer, bank gpudecode.Weight, rows int, selected []int, topK int, raw, sigmoid bool, scale float32) error
				})
				for _, bad := range [][]int{{-1}, {tc.rows}, {0, 0}, {1, 0}} {
					if err := partial.MoEAddSelected(input, logits, out, nil, bank, tc.rows, bad, topK, false, false, 1); err == nil {
						t.Fatalf("accepted invalid rows %v", bad)
					}
				}
				err = partial.MoEAddSelected(input, logits, out, nil, bank, tc.rows, selected, topK, false, false, 1)
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(initial))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			return got
		}
		full, partial := run(nil), run(tc.selected)
		for row := range tc.rows {
			want := initial
			if slices.Contains(tc.selected, row) {
				want = full
			}
			if !slices.Equal(partial[row*dim:(row+1)*dim], want[row*dim:(row+1)*dim]) {
				t.Fatalf("%d rows, selected %v: incorrect residual at row %d", tc.rows, tc.selected, row)
			}
		}
	}
}
