//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func projectQwenRows(t *testing.T, weight *ResidentQWeight, input []float32, rows, outputs int, direct bool, label string) []float32 {
	t.Helper()
	x, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	const guard = -1234567
	values := make([]float32, (rows+1)*outputs)
	for i := range values {
		values[i] = guard
	}
	out, err := NewDeviceBufferF32(values)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Release()
	rec, err := NewProfilingRecorder(12)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	rec.noWeightCache = direct
	if err := rec.QMatMulResident(x, weight, out, rows); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	profile, err := rec.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if label != "" && !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == label }) {
		t.Fatalf("rows %d missing %s: %v", rows, label, profile.Events)
	}
	if err := out.DownloadF32(values); err != nil {
		t.Fatal(err)
	}
	for _, x := range values[rows*outputs:] {
		if x != guard {
			t.Fatalf("wrote past row %d", rows)
		}
	}
	return values[:rows*outputs]
}

func TestQwenNarrowQ8Gate(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	// Alternate the specialized shapes in one process to catch shared
	// pipeline cache entries with different block counts.
	for _, shape := range [][2]int{{2048, 64}, {5120, 96}, {4096, 64}, {5120, 64}, {2048, 32}, {8192, 64}, {4096, 32}} {
		testQwenGateWidth(t, shape[0], shape[1])
	}
}

func testQwenGateWidth(t *testing.T, k, n int) {
	t.Helper()
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Sin(float64(i)*.031)) / 16
	}
	raw, err := gguf.Quantize(w, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := UploadQWeightQ8_0(raw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	input := make([]float32, 256*k)
	for i := range input {
		input[i] = float32(math.Cos(float64(i)*.017)) / 8
	}
	label := "convert.f16_to_f32"
	if k == 4096 && n == 64 || k == 2048 && n == 32 || k == 5120 && n == 96 {
		label = "qmatmul.q8_0.matrix"
	}
	for rows := 16; rows <= 256; rows++ {
		if rows > 65 && rows%32 != 0 && rows != 129 && rows != 255 {
			continue
		}
		got := projectQwenRows(t, weight, input, rows, n, true, label)
		want := projectQwenRows(t, weight, input, rows, n, false, "")
		for i, v := range got {
			if v != want[i] {
				t.Fatalf("inputs=%d rows=%d element=%d direct=%g expanded=%g", k, rows, i, v, want[i])
			}
		}
	}
}

func TestQwenPackedProjection(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	const k, n = 512, 4097
	for _, tc := range []struct {
		qt    uint32
		label string
	}{
		{qtQ4_K, "qmatmul.short.q4_k"},
		{qtQ5_K, "qmatmul.q5_k.matrix"},
		{qtQ6_K, "qmatmul.short.q6_k"},
	} {
		t.Run(tc.label, func(t *testing.T) {
			qt := tc.qt
			raw := mixedQGroupRaw(qt, n, k, 19)
			weight, err := (Backend{}).UploadQuant(raw, qt, n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer weight.Close()
			w := weight.(*ResidentQWeight)
			input := make([]float32, 128*k)
			for i := range input {
				input[i] = float32(math.Sin(float64(i)*.037)) / 1024
			}
			widths := []int{17, 18, 19, 20, 21, 22, 23, 24}
			if qt != qtQ5_K {
				widths = append(widths, 25, 27, 31, 32, 33, 34, 39, 47, 57, 63, 64, 121, 127, 128)
			}
			// Compare two- and three-tile Q4_K and Q6_K unpacking against
			// the single-tile path with independent byte and bias handling.
			referenceRows := 16
			if qt == qtQ4_K || qt == qtQ6_K {
				referenceRows = 8
				widths = append([]int{9, 10, 11, 12, 13, 14, 15, 16}, widths...)
			}
			var want []float32
			for i := 0; i < widths[len(widths)-1]; i += referenceRows {
				want = append(want, projectQwenRows(t, w, input[i*k:], referenceRows, n, true, "")...)
			}
			for _, rows := range widths {
				got := projectQwenRows(t, w, input, rows, n, true, tc.label)
				if qt != qtQ5_K && (rows == 9 || rows == 17) {
					// The last row uses a four-lane dot product instead of matrix tiles.
					start := (rows - 1) * n
					CheckProjectionTail(t, gguf.QuantType(qt), raw, input[(rows-1)*k:rows*k], got[start:])
					got = got[:start]
				}
				for i, v := range got {
					if v != want[i] {
						t.Fatalf("rows=%d element=%d packed=%g reference=%g", rows, i, v, want[i])
					}
				}
			}
		})
	}
}

// CheckProjectionTail compares the tail against a float64 dot product of the same half operands.
// The other rows must still match independent matrix fragments exactly.
func CheckProjectionTail(t *testing.T, qt gguf.QuantType, raw []byte, input, got []float32) {
	t.Helper()
	rel, _ := projectionTailError(t, qt, raw, input, got)
	t.Logf("tail relative L2 %.9g", rel)
	if !(rel < 1e-6) {
		t.Fatalf("tail relative L2 %.9g", rel)
	}
}

// Repeated weight rows can all cancel at once. Also measure each
// dot's error relative to the sum of absolute products.
func projectionTailError(t *testing.T, qt gguf.QuantType, raw []byte, input, got []float32) (relative, worst float64) {
	t.Helper()
	k := len(input)
	weights, err := gguf.Dequantize(raw, qt, len(got)*k)
	if err != nil {
		t.Fatal(err)
	}
	w := weights.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	x := tensor.WrapFloat32(tensor.Shape{k}, input).Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	var diff, energy float64
	for i, v := range got {
		var sum, scale float64
		for j, a := range x {
			product := float64(a) * float64(w[i*k+j])
			sum += product
			scale += math.Abs(product)
		}
		delta := float64(v) - sum
		if scale != 0 || delta != 0 {
			worst = max(worst, math.Abs(delta)/scale)
		}
		diff += delta * delta
		energy += sum * sum
	}
	return math.Sqrt(diff / energy), worst
}

func TestQwenProjectionTails(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, tc := range []struct {
		qt         uint32
		k, n       int
		twoRowTail bool
	}{
		{qtQ4_K, 4096, 1031, true}, {qtQ6_K, 4096, 1031, true}, {qtQ6_K, 12288, 1031, true},
		{qtQ4_K, 2048, 6144, true}, {qtQ6_K, 2048, 4096, true},
		{qtQ4_K, 2560, 9216, false}, {qtQ6_K, 2560, 4096, false},
	} {
		qt, k, n := tc.qt, tc.k, tc.n
		input := make([]float32, 59*k) // Three reference rows after the seventh full tile.
		for i := range input {
			input[i] = float32((i*37+i/17*13)%509-254) / 1000
		}
		raw := mixedQGroupRaw(qt, n, k, 19)
		weight, err := (Backend{}).UploadQuant(raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer weight.Close()
		w := weight.(*ResidentQWeight)
		project := func(x []float32, rows int) []float32 { return projectQwenRows(t, w, x, rows, n, true, "") }
		// Revisit each pipeline after a different tail size on the same tile grid.
		for _, rows := range []int{
			10, 17, 18, 11, 19, 10, 18, 17, 25, 26, 27, 33, 34, 35,
			41, 42, 43, 49, 50, 57, 58, 34, 33, 26, 25,
		} {
			got := project(input, rows)
			if tail := rows % 8; tail == 1 || tail == 2 && (rows == 26 || rows == 34 || rows == 42 || rows <= 18 && tc.twoRowTail) {
				for i := rows - tail; i < rows; i++ {
					single := project(input[(i-8)*k:], 9)
					if rows > 24 {
						rel, worst := projectionTailError(t, gguf.QuantType(qt), raw, input[i*k:(i+1)*k], got[i*n:(i+1)*n])
						t.Logf("qt %d k %d row %d relative %.9g scaled %.9g", qt, k, i, rel, worst)
						if !(worst < 1e-6) {
							t.Fatalf("scaled tail error %.9g", worst)
						}
					} else if tail == 2 && (k == 2048 || k == 12288 && rows == 18) {
						// Check the last output tile in float64 without expanding the full matrix.
						const sample = 8
						start := (n - sample) * (len(raw) / n)
						CheckProjectionTail(t, gguf.QuantType(qt), raw[start:], input[i*k:(i+1)*k], got[(i+1)*n-sample:(i+1)*n])
					}
					if !slices.Equal(got[i*n:(i+1)*n], single[8*n:]) {
						t.Fatalf("quant %d inputs %d rows %d: tail %d differs from single projection", qt, k, rows, i)
					}
				}
				got = got[:(rows-tail)*n]
			}
			// Include the partial matrix tile for shapes that keep the original reduction.
			for start := 0; start < len(got); start += 8 * n {
				count := min(8, (len(got)-start)/n)
				ref := project(input[start/n*k:], max(3, count))
				if !slices.Equal(got[start:start+count*n], ref[:count*n]) {
					t.Fatalf("quant %d inputs %d rows %d: differing tile at %d", qt, k, rows, start/n)
				}
			}
		}
	}
}
