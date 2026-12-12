//go:build !arm64

package cpu

func scaleAttentionPrefix(_ []float64, _ float64) (float64, int) {
	return 0, 0
}

func divideAttentionRow(row []float64, sum float64) {
	for i := range row {
		row[i] /= sum
	}
}
