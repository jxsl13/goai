package testutil

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// CheckRMSNormProjection validates a fused Q8_0 projection and its normalized
// sibling input against the CPU computation.
func CheckRMSNormProjection(t testing.TB, device gpudecode.RecorderFactory) {
	t.Helper()
	const k, n, eps = 4096, 64, 0.003
	input, gain, normalized := make([]float32, k), make([]float32, k), make([]float32, k)
	var squared float64
	for i := range input {
		input[i] = 0.125 * float32(math.Sin(float64(i)*0.07))
		gain[i] = 0.7 + 0.25*float32(math.Cos(float64(i)*0.31))
		squared += float64(input[i]) * float64(input[i])
	}
	scale := float32(1 / math.Sqrt(squared/k+eps))
	for i := range normalized {
		normalized[i] = input[i] * scale * gain[i]
	}
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = 0.25 * float32(math.Cos(float64(i)*0.043))
	}
	raw, err := gguf.Quantize(matrix, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := device.UploadDecodeWeight(raw, uint32(gguf.Q8_0), n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = weight.Close() })
	newBuffer := func(data []float32) gpudecode.Buffer {
		b, err := device.NewDecodeBuffer(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}

	gotNorm, gotProjection := make([]float32, k+1), make([]float32, n+1)
	const guard = -12345
	gotNorm[k], gotProjection[n] = guard, guard
	x, g, norm, out := newBuffer(input), newBuffer(gain), newBuffer(gotNorm), newBuffer(gotProjection)
	r, err := device.NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(r.Free)
	fused, ok := r.(interface {
		RMSNormProjection(x, gain gpudecode.Buffer, w gpudecode.Weight, normalized, out gpudecode.Buffer, eps float32) (bool, error)
	})
	if !ok {
		t.Fatal("recorder is missing the RMSNorm projection capability")
	}
	if used, err := fused.RMSNormProjection(x, g, weight, norm, out, eps); !used || err != nil {
		t.Fatalf("RMSNormProjection used=%v err=%v", used, err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := norm.DownloadF32(gotNorm); err != nil {
		t.Fatal(err)
	}
	if err := out.DownloadF32(gotProjection); err != nil {
		t.Fatal(err)
	}
	if gotNorm[k] != guard || gotProjection[n] != guard {
		t.Fatal("fused projection wrote beyond its outputs")
	}
	for i, value := range normalized {
		if delta := math.Abs(float64(gotNorm[i] - value)); !(delta < 2e-6) {
			t.Fatalf("normalized[%d] = %g, CPU = %g", i, gotNorm[i], value)
		}
	}
	expected, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, normalized), raw, gguf.Q8_0, n, k)
	if err != nil {
		t.Fatal(err)
	}
	for i, value := range expected.Storage().F32() {
		if delta := math.Abs(float64(gotProjection[i] - value)); !(delta < 3e-5*max(1, math.Abs(float64(value)))) {
			t.Fatalf("projection[%d] = %g, CPU = %g", i, gotProjection[i], value)
		}
	}
}
