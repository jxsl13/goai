//go:build !darwin || !arm64

package nn

func qkPeakAMX([]float32, []float32, int, int, int, int, int, float64, bool) (float64, bool) {
	return 0, false
}
