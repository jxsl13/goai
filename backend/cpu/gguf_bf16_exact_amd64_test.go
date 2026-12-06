//go:build amd64 && bf16resident && !goexperiment.simd

package cpu

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16ExactAMD64MatchesRaw(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("AVX-512 unavailable")
	}
	const k, n = 136, 256
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for i, bits := range []uint16{0, 0x8000, 1, 0x8001} {
		binary.LittleEndian.PutUint16(raw[2*i:], bits)
	}
	t.Run("finite", func(t *testing.T) { checkResidentExactAMD64(t, raw, k, n) })

	// Nonfinite results take the canonical raw-weight path for its NaN bits.
	for i, bits := range []uint16{0x7f80, 0xff80, 0x7fc4} {
		binary.LittleEndian.PutUint16(raw[2*i:], bits)
	}
	t.Run("exceptional", func(t *testing.T) { checkResidentExactAMD64(t, raw, k, n) })
}

func checkResidentExactAMD64(t *testing.T, raw []byte, k, n int) {
	t.Helper()
	weight, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	for _, rows := range []int{1, 2, 4, 8, 15, 16} {
		input := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for i := range input.Numel() {
			input.Storage().F32()[i] = float32((i*31)%89-44) / 19
		}
		want, err := gguf.QMatMul(input, raw, gguf.BF16, n, k)
		if err != nil {
			t.Fatal(err)
		}
		got, err := weight.QMatMul(input)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range want.Storage().F32() {
			if math.Float32bits(got.Storage().F32()[i]) != math.Float32bits(value) {
				t.Fatalf("rows %d, output %d: resident bits %08x, raw bits %08x", rows, i, math.Float32bits(got.Storage().F32()[i]), math.Float32bits(value))
			}
		}
	}
}
