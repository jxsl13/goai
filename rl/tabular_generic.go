//go:build !arm64 || purego || race

package rl

import "math"

func hotBlock(x []float64) int {
	found := len(x)
	for i := 0; i < len(x); i += 16 {
		var bits uint64
		for j := i; j < i+16; j += 8 {
			v := (*[8]float64)(x[j:])
			bits |= math.Float64bits(v[0]) | math.Float64bits(v[1]) | math.Float64bits(v[2]) | math.Float64bits(v[3]) |
				math.Float64bits(v[4]) | math.Float64bits(v[5]) | math.Float64bits(v[6]) | math.Float64bits(v[7])
		}
		if bits != 0 {
			if found != len(x) {
				return -1
			}
			found = i
		}
	}
	return found
}

func policyPrefix(_ []int, _ [][]float64, _ int) int { return 0 }
func nativeGreedy(_ []float64) int                   { return -1 }
