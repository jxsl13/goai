package gguf

import (
	"encoding/binary"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestLegacyQ5Blocks(t *testing.T) {
	for _, tc := range []struct {
		name        string
		format      QuantType
		header      int
		bias        int
		minimumBits uint16
		minimum     float32
	}{{"Q5_0", Q5_0, 2, 16, 0, 0}, {"Q5_1", Q5_1, 4, 0, 0xc000, -2}} {
		t.Run(tc.name, func(t *testing.T) {
			raw := make([]byte, tc.header+20)
			binary.LittleEndian.PutUint16(raw, 0x3800) // scale 0.5
			if tc.header == 4 {
				binary.LittleEndian.PutUint16(raw[2:], tc.minimumBits)
			}
			// First high bit belongs to low nibble 0. The last bit belongs
			// to high nibble 15, at output position 31.
			binary.LittleEndian.PutUint32(raw[tc.header:], 1|1<<31)
			raw[tc.header+4], raw[len(raw)-1] = 0xa3, 0x51
			want := make([]float32, blockElems)
			for i := range want {
				want[i] = -float32(tc.bias)*0.5 + tc.minimum
			}
			for i, code := range map[int]int{0: 19, 16: 10, 15: 1, 31: 21} {
				want[i] = float32(code-tc.bias)*0.5 + tc.minimum
			}
			data, err := Dequantize(raw, tc.format, blockElems)
			if err != nil {
				t.Fatal(err)
			}
			if got := data.Storage().F32(); !slices.Equal(got, want) {
				t.Fatalf("decoded block = %v, want %v", got, want)
			}
			grid := make([]float32, blockElems)
			for i := range grid {
				grid[i] = float32(i-tc.bias)*0.5 + tc.minimum
			}
			encoded, err := Quantize(tensor.WrapFloat32(tensor.Shape{blockElems}, grid), tc.format)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := Dequantize(encoded, tc.format, blockElems)
			if err != nil {
				t.Fatal(err)
			}
			if got := decoded.Storage().F32(); !slices.Equal(got, grid) {
				t.Fatalf("grid round trip = %v, want %v", got, grid)
			}
		})
	}
}
