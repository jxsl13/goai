//go:build !arm64

package simd

func scaleRowPrefix(_, _, _ []float32) int                { return 0 }
func accumulateRowPrefix(_ []float64, _, _ []float32) int { return 0 }
