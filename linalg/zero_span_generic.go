//go:build !arm64 || purego || race

package linalg

import "math"

func zeroBlocks(x []float64) bool {
	var bits uint64
	for i := 0; i < len(x); i += 8 {
		b := (*[8]float64)(x[i:])
		bits |= math.Float64bits(b[0]) | math.Float64bits(b[1]) | math.Float64bits(b[2]) | math.Float64bits(b[3]) |
			math.Float64bits(b[4]) | math.Float64bits(b[5]) | math.Float64bits(b[6]) | math.Float64bits(b[7])
	}
	return bits == 0
}
