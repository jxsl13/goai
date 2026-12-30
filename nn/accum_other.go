//go:build !arm64

package nn

func accumPrefix[T float32 | float64]([]float64, []T, bool) int { return 0 }
func meanPrefix([]float32, []float64, float64) int              { return 0 }

func accumHalfPrefix([]float64, []uint16, bool, bool) int { return 0 }
