//go:build goexperiment.simd

package cpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16WideMatchesPortable(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("packed BF16 projection instructions unavailable")
	}
	const m, n, k = 129, 288, 516
	x := tensor.New(tensor.F32, tensor.Shape{m, k})
	for i := range x.Numel() {
		x.Storage().F32()[i] = float32(i%17-8) / 8
	}
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Numel() {
		w.Storage().F32()[i] = float32(i%13-6) / 4
	}
	raw, err := gguf.Quantize(w, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	want, err := gguf.QMatMul(x, raw, gguf.BF16, n, k)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, m*n)
	if !handle.(*residentBF16Weight).matmulWide(x.Storage().F32(), got, m) {
		t.Fatal("wide BF16 projection did not use the packed kernel")
	}
	if !slices.Equal(got, want.Storage().F32()) {
		t.Fatal("wide packed projection differs from portable BF16")
	}
}
