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

func TestMetalExpandQuantizedPrefill(t *testing.T) {
	if !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp profiling")
	}
	const k, n = 512, 129
	values := func(count int, seed float64) []float32 {
		v := make([]float32, count)
		for i := range v {
			v[i] = float32(math.Sin(float64(i)*.07+seed)) * 0.125
		}
		return v
	}
	for _, tc := range []struct {
		qt    gguf.QuantType
		label string
		rows  int
	}{
		{gguf.Q8_0, "dequant.q8_0.f16", 17},
		{gguf.Q5_K, "dequant.q5_k.f16", 9},
		{gguf.Q4_0, "dequant.q4_0.f16", 9},
		{gguf.Q5_0, "dequant.q5_0.f16", 9},
		{gguf.Q5_1, "dequant.q5_1.f16", 9},
	} {
		t.Run(tc.label, func(t *testing.T) {
			m := tc.rows
			input := values(m*k, 0)
			weight := tensor.WrapFloat32(tensor.Shape{n, k}, values(n*k, .3))
			raw, err := gguf.Quantize(weight, tc.qt)
			if err != nil {
				t.Fatal(err)
			}
			resident, err := (metal.Backend{}).UploadQuant(raw, uint32(tc.qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer resident.Close()
			x := profileBuffer(t, input)
			output := make([]float32, m*n+1)
			const guard = -12345
			output[m*n] = guard
			o := profileBuffer(t, output)
			r, err := metal.NewProfilingRecorder(8)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err := r.QMatMulResident(x, resident, o, m); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := r.Profile()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label }) {
				t.Fatalf("missing weight expansion dispatch: %v", profile.Events)
			}
			if err := o.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			want, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{m, k}, input), raw, tc.qt, n, k)
			if err != nil {
				t.Fatal(err)
			}
			for i, value := range want.Storage().F32() {
				if delta := math.Abs(float64(output[i] - value)); !(delta < 2e-3*max(1, math.Abs(float64(value)))) {
					t.Fatalf("value %d: Metal %g, CPU %g", i, output[i], value)
				}
			}
			if output[m*n] != guard {
				t.Fatal("projection wrote past its output")
			}
			if tc.qt == gguf.Q5_0 || tc.qt == gguf.Q5_1 {
				eager, err := resident.QMatMul(tensor.WrapFloat32(tensor.Shape{m, k}, input))
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(eager.Storage().F32(), output[:m*n]) {
					t.Fatal("eager and recorded prefills differ")
				}
			}
		})
	}
}

func roundedQuantProjectionReference(t *testing.T, input *tensor.Tensor, raw []byte, qt gguf.QuantType, n, k int) *tensor.Tensor {
	t.Helper()
	dense, err := gguf.Dequantize(raw, qt, n*k)
	if err != nil {
		t.Fatal(err)
	}
	matrix, err := dense.Cast(tensor.F16).Cast(tensor.F32).Reshape(tensor.Shape{n, k})
	if err != nil {
		t.Fatal(err)
	}
	transposed, err := matrix.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	rounded := input.Cast(tensor.F16).Cast(tensor.F32)
	result, err := backend.Execute(backend.NewContext().WithBackend(cpu), backend.OpMatMul, []*tensor.Tensor{rounded, transposed}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return result[0]
}

type quantPrefillCase struct {
	rows  int
	label string
	half  bool
}

func TestMetalQ5KMediumPrefill(t *testing.T) {
	const label = "qmatmul.q5_k.matrix"
	testRecordedQuantPrefill(t, gguf.Q5_K, 512, 257, []quantPrefillCase{
		{9, label, true}, {16, label, true}, {31, label, true}, {41, label, true}, {49, label, true}, {64, label, true},
	})
}

func TestMetalQ4_0BatchedPrefill(t *testing.T) {
	const matrix, batch = "qmatmul.q4_0.matrix", "qmatmul.q4_0.batch"
	t.Run("Ragged", func(t *testing.T) {
		testRecordedQuantPrefill(t, gguf.Q4_0, 1024, 1025, []quantPrefillCase{
			{2, batch, false}, {3, matrix, false}, {7, matrix, false}, {8, matrix, true},
			{9, matrix, true}, {16, matrix, true}, {31, matrix, true}, {64, matrix, true},
			{65, matrix, true}, {104, matrix, true}, {120, matrix, true},
		})
	})
	t.Run("Uncached", func(t *testing.T) {
		metal.DisableWeightCacheForTest(t)
		testRecordedQuantPrefill(t, gguf.Q4_0, 2048, 257, []quantPrefillCase{{121, matrix, true}, {128, matrix, true}})
	})
	t.Run("Wide", func(t *testing.T) {
		testRecordedQuantPrefill(t, gguf.Q4_0, 4096, 2049, []quantPrefillCase{{3, batch, false}})
	})
}

func testRecordedQuantPrefill(t *testing.T, qt gguf.QuantType, k, n int, cases []quantPrefillCase) {
	t.Helper()
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)

	weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 13))
	raw, err := gguf.Quantize(weights, qt)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := (metal.Backend{}).UploadQuant(raw, uint32(qt), n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = weight.Close() })

	for _, tc := range cases {
		t.Run(fmt.Sprint(tc.rows), func(t *testing.T) {
			m := tc.rows
			input := tensor.New(tensor.F32, tensor.Shape{m, k})
			for i, value := range qmRand(m*k, 27) {
				input.Storage().F32()[i] = float32(value / 16)
			}
			var reference *tensor.Tensor
			if tc.half {
				reference = roundedQuantProjectionReference(t, input, raw, qt, n, k)
			} else {
				var err error
				reference, err = gguf.QMatMul(input, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
			}
			want := reference.Storage().F32()
			const guard = -123456
			output := make([]float32, m*n+1)
			output[m*n] = guard
			x, y := profileBuffer(t, input.Storage().F32()), profileBuffer(t, output)

			rec, err := metal.NewProfilingRecorder(8)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.QMatMulResident(x, weight.(*metal.ResidentQWeight), y, m); err != nil {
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
				return event.Label == tc.label
			}) {
				t.Fatalf("missing projection %s: %v", tc.label, profile.Events)
			}
			if err := y.DownloadF32(output); err != nil {
				t.Fatal(err)
			}
			for i, value := range want {
				if delta := math.Abs(float64(output[i] - value)); !(delta <= 2e-5*max(1, math.Abs(float64(value)))) {
					t.Fatalf("value %d: Metal %g, CPU %g", i, output[i], value)
				}
			}
			if output[m*n] != guard {
				t.Fatal("projection wrote past its output")
			}
		})
	}
}

func TestMappedLowBitMetalPrefill(t *testing.T) {
	if !metal.RecorderProfilingAvailable() {
		t.Skip("requires Metal timestamp profiling")
	}
	const m, n, k = 33, 136, 768
	const name = "output.weight"
	for _, tc := range []struct {
		qt        gguf.QuantType
		label     string
		synthetic func(n, k, seed int) []byte
	}{
		{gguf.Q2_K, "dequant.q2_k.f16", nil},
		{gguf.Q3_K, "dequant.q3_k.f16", nil},
		{gguf.Q4_1, "dequant.q4_1.f16", nil},
		{gguf.IQ4_NL, "dequant.iq4_nl.f16", syntheticIQ4NL},
		{gguf.IQ4_XS, "dequant.iq4_xs.f16", syntheticIQ4XS},
		{gguf.IQ1_S, "dequant.iq.grid.f16", syntheticIQ1S},
		{gguf.IQ1_M, "dequant.iq.grid.f16", syntheticIQ1M},
		{gguf.IQ2_XXS, "dequant.iq.grid.f16", syntheticIQ2XXS},
		{gguf.IQ2_XS, "dequant.iq.grid.f16", syntheticIQ2XS},
		{gguf.IQ2_S, "dequant.iq.grid.f16", syntheticIQ2S},
		{gguf.IQ3_XXS, "dequant.iq.grid.f16", syntheticIQ3XXS},
		{gguf.IQ3_S, "dequant.iq.grid.f16", syntheticIQ3S},
	} {
		t.Run(fmt.Sprintf("%s/%d", tc.label, tc.qt), func(t *testing.T) {
			var raw []byte
			if tc.synthetic != nil {
				raw = tc.synthetic(n, k, 91)
			} else {
				weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 17))
				var err error
				raw, err = gguf.Quantize(weights, tc.qt)
				if err != nil {
					t.Fatal(err)
				}
			}
			model := mappedProjectionFixture(t, name, raw, tc.qt, n, k)
			defer model.Close()
			resident, err := (metal.Backend{}).MapDecodeWeight(model, name)
			if err != nil {
				t.Fatal(err)
			}
			defer resident.Close()

			input := tensor.FromFloat64(tensor.Shape{m, k}, qmRand(m*k, 31)).Cast(tensor.F32)
			x := profileBuffer(t, input.Storage().F32())
			got := make([]float32, m*n+1)
			const guard = -12345
			got[m*n] = guard
			out := profileBuffer(t, got)
			r, err := metal.NewProfilingRecorder(8)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err := r.QMatMulResident(x, resident, out, m); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := r.Profile()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label }) {
				t.Fatalf("missing row-major expansion: %v", profile.Events)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			if got[m*n] != guard {
				t.Fatal("projection wrote past its output")
			}
			want, err := gguf.QMatMul(input, raw, tc.qt, n, k)
			if err != nil {
				t.Fatal(err)
			}
			var squaredError, squaredReference float64
			for i, value := range want.Storage().F32() {
				delta := float64(got[i] - value)
				squaredError += delta * delta
				squaredReference += float64(value) * float64(value)
			}
			if relative := math.Sqrt(squaredError / squaredReference); !(relative < 5e-4) {
				t.Fatalf("relative L2 error against the F32 CPU projection = %g", relative)
			}
		})
	}
}
