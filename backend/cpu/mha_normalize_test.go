package cpu

import (
	"math"
	"testing"
)

func TestScaleAttentionScoresBits(t *testing.T) {
	patterns := [][]float64{
		{math.Copysign(0, -1), 0, -math.SmallestNonzeroFloat64, -1.7},
		{0, math.Copysign(0, -1), -0.5, -31},
		{-math.MaxFloat64, -1.1, 0.173, math.SmallestNonzeroFloat64, 3.14},
		{-math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64},
	}
	for _, lenScores := range []int{0, 15, 16, 23, 48, 513} {
		for _, scale := range []float64{1, 0.173, math.SmallestNonzeroFloat64} {
			for _, pattern := range patterns {
				row := make([]float64, lenScores)
				peak := math.Inf(-1)
				for i := range row {
					row[i] = pattern[i%len(pattern)]
					value := row[i] * scale
					if value > peak {
						peak = value
					}
				}
				if got := scaleAttentionScores(row, scale); math.Float64bits(got) != math.Float64bits(peak) {
					t.Fatalf("length %d, scale %g: peak %016x, want %016x", lenScores, scale, math.Float64bits(got), math.Float64bits(peak))
				}
				for i, got := range row {
					want := pattern[i%len(pattern)] * scale
					if math.Float64bits(got) != math.Float64bits(want) {
						t.Fatalf("length %d, scale %g, index %d: got %016x, want %016x", lenScores, scale, i, math.Float64bits(got), math.Float64bits(want))
					}
				}
			}
		}
	}
}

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
