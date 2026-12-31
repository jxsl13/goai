package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQ40AllScales(t *testing.T) {
	const blocks = 1 << 16
	raw := make([]byte, blocks*18+1)[1:]
	for b := range blocks {
		block := raw[b*18:][:18]
		binary.LittleEndian.PutUint16(block, uint16(b))
		for j := range 16 {
			block[2+j] = byte(j | ((15 - j) << 4))
		}
	}
	got := make([]float32, blocks*blockElems+2)
	got[0], got[len(got)-1] = 7, 9
	dequantQ4_0Into(got[1:len(got)-1], raw)
	if got[0] != 7 || got[len(got)-1] != 9 {
		t.Fatal("wrote outside output")
	}
	var want [blockElems]float32
	for b := range blocks {
		dequantQ40Scalar(want[:], raw[b*18:])
		for j, w := range want {
			if g := got[1+b*blockElems+j]; math.Float32bits(g) != math.Float32bits(w) {
				t.Fatalf("scale %04x lane %d got %08x want %08x", b, j, math.Float32bits(g), math.Float32bits(w))
			}
		}
	}
}

func TestQ40OrderedProjection(t *testing.T) {
	for _, shape := range [][3]int{{1, 8, 32}, {1, 8, 256}, {1, 9, 512}, {1, 512, 2048}, {1, 8, 8192}, {1, 8, 8224}, {3, 64, 512}, {16, 64, 512}} {
		m, n, k := shape[0], shape[1], shape[2]
		raw, err := Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k)), Q4_0)
		if err != nil {
			t.Fatal(err)
		}
		x := benchF32(m * k)
		if k > blockElems && n == 8 {
			// Cancel widely separated terms in the first column.
			copy(raw[(k/blockElems-1)*18:], raw[:18])
			x[1], x[k-blockElems+1] = 1<<55, -1<<55
		}
		y, err := QMatMul(tensor.WrapFloat32(tensor.Shape{m, k}, x), raw, Q4_0, n, k)
		if err != nil {
			t.Fatal(err)
		}
		row := make([]float32, k)
		for c := range n {
			dequantQ40Scalar(row, raw[c*(k/blockElems)*18:])
			for r := range m {
				var sum float64
				for i, w := range row {
					sum += float64(x[r*k+i]) * float64(w)
				}
				if g := y.Storage().F32()[r*n+c]; math.Float32bits(g) != math.Float32bits(float32(sum)) {
					t.Fatalf("shape %v row %d column %d got %g want %g", shape, r, c, g, float32(sum))
				}
			}
		}
	}
}

func BenchmarkQ40Projection(b *testing.B) {
	const n, k = 768, 2048
	raw, err := Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k)), Q4_0)
	if err != nil {
		b.Fatal(err)
	}
	for _, m := range []int{1, 3, 8, 16, 128} {
		b.Run(fmt.Sprintf("rows=%d", m), func(b *testing.B) {
			x := tensor.WrapFloat32(tensor.Shape{m, k}, benchF32(m*k))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := QMatMul(x, raw, Q4_0, n, k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
