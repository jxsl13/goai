//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k_test

import (
	"encoding/binary"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQ4MinimumSignedBytes(t *testing.T) {
	const rows, cols = 4, 256
	x := tensor.New(tensor.F32, tensor.Shape{1, cols})
	sums := [8]int{-4064, -385, -129, -128, 127, 128, 385, 4064}
	for group, total := range sums {
		for i := range 32 {
			v := min(127, max(-127, total))
			x.Storage().F32()[32*group+i] = float32(v)
			total -= v
		}
	}
	raw := make([]byte, rows*144)
	var want [rows]float32
	base := [8]byte{0, 1, 7, 15, 16, 31, 32, 63}
	for row := range rows {
		b := raw[row*144:][:144]
		binary.LittleEndian.PutUint16(b[2:], 0x3c00)
		var minimum [8]byte
		for g := range minimum {
			minimum[g] = base[(g+row)%len(base)]
			want[row] -= float32(int(minimum[g]) * sums[g])
		}
		for g := range 4 {
			b[8+g] = minimum[g] | ((minimum[4+g] >> 4) << 6)
			b[12+g] = (minimum[4+g] & 15) << 4
		}
	}
	w, err := uploader(t).UploadQuant(raw, uint32(gguf.Q4_K), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	out, err := w.QMatMul(x)
	if err != nil {
		t.Fatal(err)
	}
	for i, expected := range want {
		if got := out.Storage().F32()[i]; got != expected {
			t.Fatalf("row %d: %g, want %g", i, got, expected)
		}
	}
}

func TestQ6ExtremeDots(t *testing.T) {
	const rows, cols = 4, 256
	x := tensor.New(tensor.F32, tensor.Shape{1, cols})
	for i := range cols {
		x.Storage().F32()[i] = 127
	}
	raw := make([]byte, rows*210)
	var want [rows]float32
	for row := range rows {
		b := raw[row*210:][:210]
		code := byte(0)
		if row&1 != 0 {
			code = 63
		}
		scale := int8(-128)
		if row&2 != 0 {
			scale = 127
		}
		if code == 63 {
			for i := range 192 {
				b[i] = 0xff
			}
		}
		for i := range 16 {
			b[192+i] = byte(scale)
		}
		binary.LittleEndian.PutUint16(b[208:], 0x3c00)
		want[row] = float32((int(code) - 32) * int(scale) * 127 * cols)
	}
	w, err := uploader(t).UploadQuant(raw, uint32(gguf.Q6_K), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	out, err := w.QMatMul(x)
	if err != nil {
		t.Fatal(err)
	}
	for i, expected := range want {
		if got := out.Storage().F32()[i]; got != expected {
			t.Fatalf("row %d: %g, want %g", i, got, expected)
		}
	}
}
