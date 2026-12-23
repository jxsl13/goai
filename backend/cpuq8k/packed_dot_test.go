//go:build cgo && (arm64 || amd64) && (darwin || linux)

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

// Each input selects a different 32-value group. The four output lanes
// carry distinct scales so a shared lane permutation cannot pass by
// making the same mistake in both decode and prefill.
func TestQ4ScaleLanes(t *testing.T) {
	const outputs, cols = 4, 256
	raw := make([]byte, outputs*144)
	scales := [8]byte{0, 1, 7, 15, 16, 31, 32, 63}
	for row := range outputs {
		block := raw[row*144:][:144]
		binary.LittleEndian.PutUint16(block, 0x3c00)
		for g := range 4 {
			lo, hi := scales[(g+row)%8], scales[(g+4+row)%8]
			block[4+g] = lo | ((hi >> 4) << 6)
			block[12+g] = hi & 15
		}
		for i := range block[16:] {
			block[16+i] = 0x11
		}
	}
	w, err := uploader(t).UploadQuant(raw, uint32(gguf.Q4_K), outputs, cols)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	for _, rows := range []int{1, 8, 32} {
		x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range rows {
			x.Storage().F32()[i*cols+(i%8)*32] = 127
		}
		out, err := w.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		for i, got := range out.Storage().F32()[:rows*outputs] {
			want := 127 * float32(scales[(i/outputs+i%outputs)%8])
			if got != want {
				t.Fatalf("rows %d, output %d: got %g, want %g", rows, i, got, want)
			}
		}
	}
}

// Every code is 33 (a signed value of one). Select each group in turn
// to check sign extension and lane order independently of another kernel.
func TestQ6ScaleLanes(t *testing.T) {
	const outputs, cols = 4, 256
	scales := [...]int8{-128, 127, -1, 0, 1, -64, 63, -32, 31, -16, 15, -8, 7, -4, 3, -2}
	raw := make([]byte, outputs*210)
	for row := range outputs {
		block := raw[row*210:][:210]
		for i := range 128 {
			block[i] = 0x11
		}
		for i := range 64 {
			block[128+i] = 0xaa
		}
		for g := range scales {
			block[192+g] = byte(scales[(g+row)%len(scales)])
		}
		binary.LittleEndian.PutUint16(block[208:], 0x3c00)
	}
	w, err := uploader(t).UploadQuant(raw, uint32(gguf.Q6_K), outputs, cols)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	for g := range scales {
		x := tensor.New(tensor.F32, tensor.Shape{1, cols})
		x.Storage().F32()[16*g] = 127
		out, err := w.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		for row, got := range out.Storage().F32()[:outputs] {
			want := 127 * float32(scales[(g+row)%len(scales)])
			if got != want {
				t.Fatalf("group %d, output %d: got %g, want %g", g, row, got, want)
			}
		}
	}
}
