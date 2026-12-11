//go:build darwin && cgo

package metal_test

import (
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
