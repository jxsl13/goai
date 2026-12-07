//go:build !arm64

package cpu

func divideAttentionRow(row []float64, sum float64) {
	for i := range row {
		row[i] /= sum
	}
}
