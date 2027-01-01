//go:build !arm64

package nn

func cautiousPrefix[T float32 | float64](_ []T, _, _, _ []float64, _, _, _, _, _, _ float64) (int, int) {
	return 0, 0
}

func cautiousApply[T float32 | float64](_ []T, _ []float64, _, _ float64) int { return 0 }
