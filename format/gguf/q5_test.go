package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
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

func q50TestData(blocks int) []byte {
	raw := make([]byte, blocks*q50BlockSize+1)[1:]
	for i := range raw {
		raw[i] = byte(i*37 + i/53)
	}
	for b := range blocks {
		binary.LittleEndian.PutUint16(raw[b*q50BlockSize:], uint16(0x3000+b%4096))
	}
	return raw
}

func TestQ50AllScales(t *testing.T) {
	const blocks = 1 << 16
	raw := q50TestData(blocks)
	for b := range blocks {
		binary.LittleEndian.PutUint16(raw[b*q50BlockSize:], uint16(b))
	}
	got := make([]float32, blocks*blockElems+2)
	got[0], got[len(got)-1] = 7, 9
	dequantQ5_0Into(got[1:len(got)-1], raw)
	if got[0] != 7 || got[len(got)-1] != 9 {
		t.Fatal("wrote outside output")
	}
	var want [blockElems]float32
	for b := range blocks {
		dequantQ5Into(want[:], raw[b*q50BlockSize:], false)
		for j, w := range want {
			if g := got[1+b*blockElems+j]; math.Float32bits(g) != math.Float32bits(w) {
				t.Fatalf("scale %04x lane %d got %08x want %08x", b, j, math.Float32bits(g), math.Float32bits(w))
			}
		}
	}
}

func TestQ50OrderedProjection(t *testing.T) {
	for _, shape := range [][2]int{{8, 32}, {8, 256}, {9, 512}, {64, 2688}, {512, 4096}, {16, 8192}, {8, 8224}} {
		n, k := shape[0], shape[1]
		raw := q50TestData(n * k / blockElems)
		x := make([]float32, k)
		for i := range x {
			x[i] = float32(i%43-21) / 17
		}
		checkQ50Projection(t, raw, x, n, k)
		if k == blockElems {
			continue
		}
		// Equal weights at the ends of the first row force cancellation.
		copy(raw[(k/blockElems-1)*q50BlockSize:], raw[:q50BlockSize])
		x[0], x[k-blockElems] = 1<<55, -1<<55
		checkQ50Projection(t, raw, x, n, k)
	}
}

func checkQ50Projection(t *testing.T, raw []byte, x []float32, n, k int) {
	t.Helper()
	y, err := QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, x), raw, Q5_0, n, k)
	if err != nil {
		t.Fatal(err)
	}
	row := make([]float32, k)
	for c, g := range y.Storage().F32()[:n] {
		dequantQ5Into(row, raw[c*(k/blockElems)*q50BlockSize:], false)
		var sum float64
		for i, w := range row {
			sum += float64(x[i]) * float64(w)
		}
		if math.Float32bits(g) != math.Float32bits(float32(sum)) {
			t.Fatalf("n=%d k=%d column %d got %g want %g", n, k, c, g, float32(sum))
		}
	}
}

func BenchmarkQ50Projection(b *testing.B) {
	const n, k = 2048, 2688
	raw := q50TestData(n * k / blockElems)
	for _, m := range []int{1, 16, 128} {
		b.Run(fmt.Sprintf("rows=%d", m), func(b *testing.B) {
			x := tensor.New(tensor.F32, tensor.Shape{m, k})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%43-21) / 17
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := QMatMul(x, raw, Q5_0, n, k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
