//go:build vulkan && cgo

package vulkan

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/tensor"
)

// §T414 (parity with metal §T413): the record-mode quantized matmul — Recorder.QMatMulResident over
// a resident Q8_0 weight — matches the existing (ref-validated) ResidentQWeight.QMatMul, and chains
// with a record-mode SiLU in one command buffer.
func TestVulkanRecorderQMatMulResident(t *testing.T) {
	if !Available() {
		t.Skip("vulkan: no compute-capable device (§V4)")
	}
	const m, k, n = 3, 64, 24
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	ws := w.Storage().F32()
	for i := range ws {
		ws[i] = float32((i%17)-8) * 0.05
	}
	wq, err := gguf.Quantize(w, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	rwi, err := Backend{}.UploadQuant(wq, uint32(gguf.Q8_0), n, k)
	if err != nil {
		t.Fatal(err)
	}
	rw := rwi.(*ResidentQWeight)
	defer rw.Close()

	xs := make([]float32, m*k)
	for i := range xs {
		xs[i] = float32((i%13)-6) * 0.1
	}
	xt := tensor.New(tensor.F32, tensor.Shape{m, k})
	copy(xt.Storage().F32(), xs)
	refOut, err := rw.QMatMul(xt)
	if err != nil {
		t.Fatal(err)
	}

	x, err := NewDeviceBufferF32(xs)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	o, _ := NewDeviceBufferF32(make([]float32, m*n))
	defer o.Release()
	act, _ := NewDeviceBufferF32(make([]float32, m*n))
	defer act.Release()

	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	if err := r.QMatMulResident(x, rw, o, m); err != nil {
		t.Fatal(err)
	}
	if err := r.Unary(o, act, unarySiLU); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	r.Free()

	got := make([]float32, m*n)
	if err := o.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	gotAct := make([]float32, m*n)
	if err := act.DownloadF32(gotAct); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		want := refOut.AtF64(i/n, i%n)
		if math.Abs(float64(got[i])-want) > 1e-4*math.Max(1, math.Abs(want)) {
			t.Fatalf("qmatmul[%d]: recorder %v vs resident %v", i, got[i], want)
		}
		silu := want / (1.0 + math.Exp(-want))
		if math.Abs(float64(gotAct[i])-silu) > 1e-3*math.Max(1, math.Abs(silu)) {
			t.Fatalf("chained silu[%d]: %v vs want %v", i, gotAct[i], silu)
		}
	}
}

func TestVulkanDecoderDenseProjection(t *testing.T) {
	if !Available() {
		t.Skip("Vulkan unavailable")
	}
	const m, k, n = 2, 7, 3
	dev := Backend{}
	values := []float32{0.25, -0.5, 0.125, 1, -2, 4, -0.25, 2, 0.1, -0.3, 0.5, 0.3, -0.7, 0.6}
	input := tensor.New(tensor.F32, tensor.Shape{m, k})
	copy(input.Storage().F32(), values)
	x, err := dev.NewDecodeBuffer(values)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = float32(i-7) * 0.237
	}
	for _, qt := range []gguf.QuantType{gguf.F16, gguf.F32} {
		data, err := gguf.Quantize(weights, qt)
		if err != nil {
			t.Fatal(err)
		}
		want, err := gguf.QMatMul(input, data, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		w, err := dev.UploadDecodeWeight(data, uint32(qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer w.Close()
		got := make([]float32, m*n)
		out, err := dev.NewDecodeBuffer(got)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Release()
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		if err := rec.QMatMulResident(x, w, out, m); err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, ref := range want.Storage().F32() {
			if !(math.Abs(float64(got[i])-float64(ref)) <= 2e-5) {
				t.Fatalf("format %d output %d: Vulkan=%g CPU=%g", qt, i, got[i], ref)
			}
		}
	}
}

func TestRMSNormQ8Projection(t *testing.T) {
	if !computeShuffle32Supported {
		t.Skip("requires 32-lane compute subgroups with shuffle")
	}
	t.Run("4096x64", func(t *testing.T) { testutil.CheckRMSNormProjection(t, Backend{}, 4096, 64) })
	t.Run("5120x96", func(t *testing.T) { testutil.CheckRMSNormProjection(t, Backend{}, 5120, 96) })
}

func TestRMSNormF32MatVec(t *testing.T) {
	if !rmsNormMatVecSupported {
		t.Skip("requires 512 compute invocations with 32-lane subgroups")
	}
	for _, k := range []int{2048, 2560} {
		testutil.CheckRMSNormMatVec(t, Backend{}, k)
	}
}
