package cpu

import "math"

//go:noescape
func divideAttentionRowNEON(row *float64, count int, sum float64)

//go:noescape
func scaleAttentionScoresNEON(scores *float64, count int, scale float64) float64

func scaleAttentionPrefix(scores []float64, scale float64) (float64, int) {
	if len(scores) < 16 {
		return 0, 0
	}
	count := len(scores) &^ 7
	return scaleAttentionScoresNEON(&scores[0], count, scale), count
}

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
