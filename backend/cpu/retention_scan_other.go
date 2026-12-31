//go:build !arm64

package cpu

func retentionEight(_, _, _, _ []float32, _ []float64, _, _, _, _, _, _ int, _ float64) bool {
	return false
}
