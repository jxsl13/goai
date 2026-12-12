//go:build cgo

package bf16amx

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

func TestFiniteF32Blocks(t *testing.T) {
	var storage [66]float32
	values := storage[1:65]
	finiteBits := [4]uint32{0x7f7fffff, 0xff7fffff, 1, 0x80000000}
	for i := range values {
		values[i] = math.Float32frombits(finiteBits[i%len(finiteBits)])
	}
	storage[0], storage[65] = float32(math.NaN()), float32(math.Inf(-1))
	if !finiteF32Blocks(&values[0], len(values)) {
		t.Fatal("declined a finite output view")
	}
	for _, bits := range []uint32{0x7f800000, 0xff800000, 0x7f800001, 0xffc00001} {
		for i, value := range values {
			values[i] = math.Float32frombits(bits)
			if finiteF32Blocks(&values[0], len(values)) {
				t.Fatalf("accepted nonfinite bits %#08x at %d", bits, i)
			}
			values[i] = value
		}
	}
}

func TestHalfAMXMatchesRoundedOperands(t *testing.T) {
	if !available {
		t.Skip("requires physical M2 AMX")
	}
	t.Run("full", func(t *testing.T) {
		checkHalfAMX(t, 64, 128, nil, 0)
	})
	t.Run("partial-first-tile", func(t *testing.T) {
		checkHalfAMX(t, 17, 512, nil, 0)
	})
	t.Run("unaligned-partial-tile", func(t *testing.T) {
		checkHalfAMX(t, 65, 256, nil, 1)
	})
	t.Run("partial-final-chunk", func(t *testing.T) {
		checkHalfAMX(t, 513, 128, []int{0, 511, 512}, 0)
	})
	t.Run("wide", func(t *testing.T) {
		// 8 MiB of activation scratch holds 448 tiled rows at this width.
		// Check both sides of that split and the end of the last chunk.
		checkHalfAMX(t, 480, 8960, []int{0, 447, 448, 479}, 0)
	})
}

func checkHalfAMX(t *testing.T, m, k int, rows []int, offset int) {
	t.Helper()
	const n = 128
	x := tensor.New(tensor.F32, tensor.Shape{m, k})
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .635))
	}
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Cos(float64(i) * .137))
	}
	input, weights := x.Storage().F32(), w.Storage().F32()
	packedOrder := make([]float32, len(weights))
	for col := range n {
		tile, within := col&^31, col%32
		lane := tile + 2*(within%16) + within/16
		copy(packedOrder[lane*k:][:k], weights[col*k:][:k])
	}
	storage := make([]float32, offset+m*n+1)
	const guard = -123.5
	storage[0], storage[len(storage)-1] = guard, guard
	output := storage[offset : offset+m*n]
	projection := F16Projection{
		Output:  output,
		Columns: n,
		Pack: func(dst []uint16, col int) {
			for c := 0; c < 32; c += 4 {
				packF16Four(&dst[c], &packedOrder[(col+c)*k], k)
			}
		},
	}
	if !PackedF16Group(input, m, k, func(tiles, _ int, body func(int, int)) {
		parallel.Rows(tiles, body)
	}, []F16Projection{projection}) {
		t.Fatal("declined eligible shape")
	}
	if storage[len(storage)-1] != guard || offset != 0 && storage[0] != guard {
		t.Fatal("tile store wrote outside the output view")
	}
	x16 := x.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	w16 := w.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	if rows == nil {
		rows = make([]int, m)
		for i := range rows {
			rows[i] = i
		}
	}
	for _, i := range rows {
		for j := range n {
			var want float32
			for feature := range k {
				want = float32(math.FMA(float64(x16[i*k+feature]), float64(w16[j*k+feature]), float64(want)))
			}
			if math.Float32bits(want) != math.Float32bits(output[i*n+j]) {
				t.Fatalf("row %d col %d: got %g want %g", i, j, output[i*n+j], want)
			}
		}
	}
}
