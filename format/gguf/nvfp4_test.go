package gguf

import (
	"bytes"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestNVFP4WireRowsAndMatMul(t *testing.T) {
	const width, rows = 128, 2
	var encoded bytes.Buffer
	w := writer{w: &encoded}
	w.u32(magic)
	w.u32(3)
	w.u64(1)
	w.u64(0)
	w.str("experts")
	w.u32(2)
	w.u64(width)
	w.u64(rows)
	w.u32(40)
	w.u64(0)
	w.pad(int((32 - w.n%32) % 32))

	// Codes 1 and 15 are 0.5 and -6. Scale codes below cover a subnormal,
	// ordinary fractional scale, maximum finite scale, and reserved NaN.
	scales := []byte{0x01, 0x3c, 0x7e, 0x7f}
	decodedScales := []float32{1.0 / 512, 1.5, 448, 0}
	want := make([]float32, rows*width)
	for block := range rows * width / 64 {
		var packed [36]byte
		for group := range 4 {
			j := (block + group) % len(scales)
			packed[group] = scales[j]
			for lane := range 8 {
				packed[4+group*8+lane] = 0xf1
				start := block*64 + group*16 + lane
				want[start], want[start+8] = 0.5*decodedScales[j], -6*decodedScales[j]
			}
		}
		w.write(packed[:])
	}
	if w.err != nil {
		t.Fatal(w.err)
	}
	raw, err := ReadRaw(bytes.NewReader(encoded.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	matrix := raw.Tensors["experts"]
	if matrix.GGType != uint32(NVFP4) || len(matrix.Data) != 4*36 {
		t.Fatalf("got type %d with %d bytes", matrix.GGType, len(matrix.Data))
	}
	eager, err := Read(bytes.NewReader(encoded.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if got := eager.Tensors["experts"].Storage().F32(); !slices.Equal(got, want) {
		t.Fatal("NVFP4 eager values differ from the wire fixture")
	}
	gather := make([]float32, rows*width)
	if err := matrix.GatherRowsF32(gather, []int{1, 0}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gather[:width], want[width:]) || !slices.Equal(gather[width:], want[:width]) {
		t.Fatal("NVFP4 row gather differs from the wire fixture")
	}
	for _, tokens := range []int{1, 3} {
		x := tensor.New(tensor.F32, tensor.Shape{tokens, width})
		input := x.Storage().F32()
		for i := range input {
			input[i] = float32(i%19-9) / 8
		}
		out, err := QMatMul(x, matrix.Data, NVFP4, rows, width)
		if err != nil {
			t.Fatal(err)
		}
		for i, got := range out.Storage().F32() {
			var expected float64
			for j, value := range input[i/rows*width:][:width] {
				expected += float64(value) * float64(want[i%rows*width+j])
			}
			if got != float32(expected) {
				t.Fatalf("for %d tokens, output %d = %g, want %g", tokens, i, got, expected)
			}
		}
	}
	if _, err := Dequantize(matrix.Data[:35], NVFP4, 64); err == nil {
		t.Fatal("accepted a truncated NVFP4 block")
	}
	if _, err := Dequantize(matrix.Data[:36], NVFP4, 63); err == nil {
		t.Fatal("accepted a nonaligned NVFP4 tensor")
	}
}
