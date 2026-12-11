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

func TestMetalQ5KMediumPrefill(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)

	const k, n = 512, 257
	weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 13))
	raw, err := gguf.Quantize(weights, gguf.Q5_K)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := (metal.Backend{}).UploadQuant(raw, uint32(gguf.Q5_K), n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = weight.Close() })

	for _, m := range []int{9, 16, 31, 49, 64} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			input := tensor.New(tensor.F32, tensor.Shape{m, k})
			for i, value := range qmRand(m*k, 27) {
				input.Storage().F32()[i] = float32(value / 16)
			}
			want := roundedQuantProjectionReference(t, input, raw, gguf.Q5_K, n, k).Storage().F32()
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
				return event.Label == "qmatmul.q5_k.matrix"
			}) {
				t.Fatalf("missing Q5_K matrix projection: %v", profile.Events)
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
