//go:build cgo && !goexperiment.simd

package cpuq8k_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentSwiGLUIntoMatchesSeparateProjections(t *testing.T) {
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	fused, ok := b.(interface {
		QMatMulResidentSwiGLUInto(*tensor.Tensor, [3]backend.ResidentWeight, [3]*tensor.Tensor) bool
	})
	if !ok {
		t.Skip("requires a native SwiGLU backend")
	}
	const input, hidden, output = 256, 1024, 512
	makeWeight := func(rows, cols int, qt gguf.QuantType, large bool) backend.ResidentWeight {
		t.Helper()
		w := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(math.Sin(float64(i) * 0.731))
			if large {
				w.Storage().F32()[i] = 128
			}
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		handle, err := b.(backend.ResidentQuantMatMuler).UploadQuant(raw, uint32(qt), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = handle.Close() })
		return handle
	}
	handles := [3]backend.ResidentWeight{
		makeWeight(hidden, input, gguf.Q4_K, false),
		makeWeight(hidden, input, gguf.Q4_K, false),
		makeWeight(output, hidden, gguf.Q6_K, false),
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, input})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = 1
	}
	out := [3]*tensor.Tensor{
		tensor.New(tensor.F32, tensor.Shape{1, hidden}),
		tensor.New(tensor.F32, tensor.Shape{1, hidden}),
		tensor.New(tensor.F32, tensor.Shape{1, output}),
	}
	pair, used, err := b.(backend.ResidentQuantMatMulGrouper).QMatMulResidentGroup(x, handles[:2])
	if err != nil || !used {
		t.Fatalf("separate gate/up projections did not run: %v", err)
	}
	if !b.(backend.SwiGLUInPlaceFuser).FuseSwiGLUInPlace(pair[0], pair[1]) {
		t.Fatal("separate SwiGLU did not run")
	}
	want, err := handles[2].QMatMul(pair[0])
	if err != nil {
		t.Fatal(err)
	}
	check := func() {
		t.Helper()
		if !fused.QMatMulResidentSwiGLUInto(x, handles, out) {
			t.Fatal("native SwiGLU did not run")
		}
		if !slices.Equal(out[2].Storage().F32(), want.Storage().F32()) {
			t.Fatal("native SwiGLU changed the down projection")
		}
	}
	check()
	rejected := handles
	rejected[0] = makeWeight(hidden, input, gguf.Q4_K, true)
	if fused.QMatMulResidentSwiGLUInto(x, rejected, out) {
		t.Fatal("accepted gate values outside the native activation range")
	}
	check()
	for _, value := range x.Storage().F32() {
		if value != 1 {
			t.Fatal("native SwiGLU changed its input")
		}
	}
}
