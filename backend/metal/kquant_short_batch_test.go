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
		testKQuantShortBatch(t, gguf.Q4_K, 512, 2, "qmatmul.q4_k.matrix")
	})
	t.Run("Q6_K", func(t *testing.T) {
		testKQuantShortBatch(t, gguf.Q6_K, 768, 3, "qmatmul.q6_k.matrix")
	})
}

func testKQuantShortBatch(t *testing.T, quant gguf.QuantType, k, minRows int, label string) {
	t.Helper()
	const n, rows = 2049, 8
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
			for i, value := range got[:m*n] {
				delta := math.Abs(float64(value) - float64(want[i]))
				if !(delta <= 2e-5*math.Max(1, math.Abs(float64(want[i])))) {
					t.Fatalf("M=%d output[%d]=%g, want %g", m, i, value, want[i])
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
