//go:build goexperiment.simd && amxhalf

package bf16amx

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestHalfAMXMatchesRoundedOperands(t *testing.T) {
	const m, n, k = 64, 128, 128
	if !Eligible(m, n, k) {
		t.Skip("requires physical M2 AMX")
	}
	x := tensor.New(tensor.F32, tensor.Shape{m, k})
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .635))
	}
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Cos(float64(i) * .137))
	}
	input, weights := x.Storage().F32(), w.Storage().F32()
	output := make([]float32, m*n)
	if !PackedF16(input, output, m, n, k, func(tiles, _ int, body func(int, int)) { body(0, tiles) }, func(dst []uint16, col int) {
		for c := 0; c < 32; c += 4 {
			packF16Four(&dst[c], &weights[(col+c)*k], k)
		}
	}) {
		t.Fatal("declined eligible shape")
	}
	x16 := x.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	w16 := w.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
	for i := range m {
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
