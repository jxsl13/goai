package cpu

import "math"

//go:noescape
func divideAttentionRowNEON(row *float64, count int, sum float64)

func divideAttentionRow(row []float64, sum float64) {
	if len(row) >= 16 && sum > 0 && sum <= math.MaxFloat64 {
		count := len(row) &^ 7
		divideAttentionRowNEON(&row[0], count, sum)
		row = row[count:]
	}
	for i := range row {
		row[i] /= sum
	}
}
