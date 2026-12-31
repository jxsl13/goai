package linalg

import "math"

// zeroSpan only skips positive zeros. Tiny values, non-finite entries
// and negative zero still reach the original bandwidth checks.
func zeroSpan(x []float64) bool {
	if len(x) >= 16 {
		n := len(x) &^ 15
		if !zeroBlocks(x[:n]) {
			return false
		}
		x = x[n:]
	}
	for _, v := range x {
		if math.Float64bits(v) != 0 {
			return false
		}
	}
	return true
}
