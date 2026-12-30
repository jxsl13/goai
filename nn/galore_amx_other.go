//go:build !darwin || !arm64

package nn

func galoreAMX[T float32 | float64]([]T, []float64, []float64, [][]float64, bool, int, int, float64, bool) bool {
	return false
}
