package cpu

import (
	"math"
	"testing"
)

func TestDivideAttentionRowBits(t *testing.T) {
	numerators := []float64{
		0, math.Copysign(0, -1), math.SmallestNonzeroFloat64, math.MaxFloat64,
		math.Inf(1), math.Inf(-1), math.Float64frombits(0x7ff8000000000034),
		0.000125, 0.173, 1, -0.317,
	}
	for _, size := range []int{0, 15, 16, 23, 48, 513} {
		for _, sum := range []float64{1.71, 3.14, 513, math.SmallestNonzeroFloat64, 0, math.Inf(1), math.NaN()} {
			row := make([]float64, size)
			for i := range row {
				row[i] = numerators[i%len(numerators)]
			}
			divideAttentionRow(row, sum)
			for i, got := range row {
				want := numerators[i%len(numerators)] / sum
				if math.Float64bits(got) != math.Float64bits(want) && !(math.IsNaN(got) && math.IsNaN(want)) {
					t.Fatalf("length %d, sum %g, index %d: got %016x, want %016x", size, sum, i, math.Float64bits(got), math.Float64bits(want))
				}
			}
		}
	}
}
