package fmath

import "slices"

//go:noescape
func argmaxBlocksF32NEON(values *float32, blocks int) (start int, peak float32)

//go:noescape
func argmaxBlocksF64NEON(values *float64, blocks int) (start int, peak float64)

func vectorArgmax[T float32 | float64](values []T) int {
	blocks := len(values) / argmaxBlockSize
	best := -1
	var peak T
	switch row := any(values).(type) {
	case []float32:
		start, value := argmaxBlocksF32NEON(&row[0], blocks)
		best, peak = start, T(value)
	case []float64:
		start, value := argmaxBlocksF64NEON(&row[0], blocks)
		best, peak = start, T(value)
	}
	if best < 0 {
		return -1
	}
	end := best + argmaxBlockSize
	best += slices.Index(values[best:end], peak)
	tail := blocks * argmaxBlockSize
	for i, v := range values[tail:] {
		if v > peak {
			best, peak = tail+i, v
		}
	}
	return best
}
