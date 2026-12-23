//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestKQuantShortBatchWithoutExpandedWeights(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	SetWeightCacheGB(0)
	t.Cleanup(func() { SetWeightCacheGB(4) })

	t.Run("Q4_K", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q4_K, 512, 2049, 2, "qmatmul.q4_k.matrix")
	})
	t.Run("Q4_KWideOutput", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q4_K, 2048, 4097, 3, "qmatmul.q4_k.matrix")
	})
	t.Run("Q4_KFFNDown", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q4_K, 5632, 2049, 3, "qmatmul.q4_k.matrix")
	})
	t.Run("Q5_K", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q5_K, 2048, 257, 2, "qmatmul.q5_k.matrix")
	})
	t.Run("Q5_KWideOutput", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q5_K, 512, 4097, 2, "qmatmul.q5_k.matrix")
	})
	t.Run("Q6_K", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q6_K, 768, 2049, 3, "qmatmul.q6_k.matrix")
	})
}

func testKQuantShortBatch(t *testing.T, quant gguf.QuantType, k, n, minRows int, label string) {
	t.Helper()
	const rows = 8
	raw := mixedQGroupRaw(uint32(quant), n, k, 19)
	weight, err := (Backend{}).UploadQuant(raw, uint32(quant), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()

	input := make([]float32, rows*k)
	for i := range input {
		input[i] = float32(math.Sin(float64(i)*0.07)) / 32
	}
	x, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	ref, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, k}, input), raw, quant, n, k)
	if err != nil {
		t.Fatal(err)
	}
	want := ref.Storage().F32()

	for m := 1; m <= rows; m++ {
		t.Run(strconv.Itoa(m), func(t *testing.T) {
			const guard = -12345
			got := make([]float32, (rows+1)*n)
			for i := range got {
				got[i] = guard
			}
			out, err := NewDeviceBufferF32(got)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			rec, err := NewProfilingRecorder(8)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.QMatMulResident(x, weight.(*ResidentQWeight), out, m); err != nil {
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
			matrix := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool {
				return e.Label == label
			})
			if matrix != (m >= minRows) {
				t.Fatalf("M=%d matrix path=%t, events %v", m, matrix, profile.Events)
			}
			for row := range m {
				refRow := want[row*n:][:n]
				// Scale by the row maximum so cancellation in a single dot
				// does not turn small FP32 accumulation differences into failures.
				scale := 1.0
				for _, value := range refRow {
					scale = max(scale, math.Abs(float64(value)))
				}
				for col, value := range got[row*n:][:n] {
					delta := math.Abs(float64(value) - float64(refRow[col]))
					if !(delta <= 2e-5*scale) {
						t.Fatalf("M=%d row %d column %d: got %g, want %g (row scale %g)", m, row, col, value, refRow[col], scale)
					}
				}
			}
			for _, value := range got[m*n:] {
				if value != guard {
					t.Fatalf("M=%d wrote into the output guard", m)
				}
			}
		})
	}
}

func TestKQuantShortPrefillTrailingColumns(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	SetWeightCacheGB(1)
	t.Cleanup(func() { SetWeightCacheGB(0); SetWeightCacheGB(4) })

	for _, test := range []struct {
		name  string
		quant uint32
		bytes int
		label string
	}{
		{"Q4_K", qtQ4_K, 144, "qmatmul.short.q4_k"},
		{"Q6_K", qtQ6_K, 210, "qmatmul.short.q6_k"},
	} {
		t.Run(test.name, func(t *testing.T) {
			const k, padded, rows = 512, 520, 17
			input := make([]float32, rows*k)
			for i := range input {
				input[i] = float32(math.Sin(float64(i)*0.037)) / 32
			}
			x, err := NewDeviceBufferF32(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			raw := mixedQGroupRaw(test.quant, padded, k, 19)
			project := func(n, m int) []float32 {
				t.Helper()
				w, err := (Backend{}).UploadQuant(raw[:n*(k/256)*test.bytes], test.quant, n, k)
				if err != nil {
					t.Fatal(err)
				}
				defer w.Close()
				const guard = -12345
				result := make([]float32, m*n+16)
				for i := range result {
					result[i] = guard
				}
				y, err := NewDeviceBufferF32(result)
				if err != nil {
					t.Fatal(err)
				}
				defer y.Release()
				rec, err := NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResident(x, w.(*ResidentQWeight), y, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
					return event.Label == test.label
				}) {
					t.Fatalf("%dx%d projection missed %s: %v", m, n, test.label, profile.Events)
				}
				if err := y.DownloadF32(result); err != nil {
					t.Fatal(err)
				}
				for _, value := range result[m*n:] {
					if value != guard {
						t.Fatalf("%dx%d projection overwrote its output guard", m, n)
					}
				}
				return result[:m*n]
			}
			for _, m := range []int{2, 8, 17} {
				want := project(padded, m)
				for n := padded - 7; n < padded; n++ {
					got := project(n, m)
					for i := 0; i < m; i++ {
						for column, value := range got[i*n:][:n] {
							if v := want[i*padded+column]; math.Float32bits(value) != math.Float32bits(v) {
								t.Fatalf("%dx%d row %d column %d: got %g, aligned %g", m, n, i, column, value, v)
							}
						}
					}
				}
			}
		})
	}
}

func TestNarrowKVPrefill(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	const k = 2048
	const rows = 127
	input := make([]float32, rows*k)
	for i := range input {
		input[i] = float32((i*37+i/17*13)%509-254) / 1024
	}
	for _, tc := range []struct {
		qt    gguf.QuantType
		label string
	}{{gguf.Q4_K, "qmatmul.short.q4_k"}, {gguf.Q6_K, "qmatmul.short.q6_k"}} {
		t.Run(tc.label, func(t *testing.T) {
			for _, n := range []int{128, 256, 511} {
				raw := mixedQGroupRaw(uint32(tc.qt), n, k, 19)
				weight, err := (Backend{}).UploadQuant(raw, uint32(tc.qt), n, k)
				if err != nil {
					t.Fatal(err)
				}
				defer weight.Close()
				ref, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, k}, input), raw, tc.qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				want := ref.Storage().F32()
				// These inputs and block values are exactly representable in half
				// precision. Cover every transition between shared and split packs.
				for m := 65; m <= rows; m++ {
					got := projectQwenRows(t, weight.(*ResidentQWeight), input, m, n, true, tc.label)
					for i, v := range got {
						if v != want[i] {
							t.Fatalf("%d rows, %d outputs, element %d: got %g, want %g", m, n, i, v, want[i])
						}
					}
				}
			}
		})
	}
}
