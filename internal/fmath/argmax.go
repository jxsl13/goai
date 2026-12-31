package fmath

import (
	"math"
	"runtime"
	"slices"
)

const argmaxBlockSize = 128

// TryRowPeak returns the first maximum index for whole vector blocks.
// Decline rows containing NaNs, signed-zero peaks and unsupported layouts
// so callers can retain their own reduction and tie semantics.
func TryRowPeak[T float32 | float64](values []T) (int, bool) {
	if len(values) >= argmaxBlockSize && len(values)%argmaxBlockSize == 0 {
		if i := vectorArgmax(values); i >= 0 && values[i] != 0 {
			return i, true
		}
	}
	return 0, false
}

// RowMax returns the first maximum, skipping NaNs as a left-to-right
// greater-than scan would. Empty and all-NaN rows return negative infinity.
func RowMax[T float32 | float64](values []T) float64 {
	if len(values) >= argmaxBlockSize {
		if i := vectorArgmax(values); i >= 0 {
			return float64(values[i])
		}
	}
	peak := math.Inf(-1)
	for _, x := range values {
		if v := float64(x); v > peak {
			peak = v
		}
	}
	return peak
}

// Argmax returns the first index of the largest non-NaN value. It returns
// zero if no value exceeds negative infinity, including for an empty slice.
func Argmax[T float32 | float64](values []T) int {
	if len(values) < argmaxBlockSize {
		return scalarArgmax(values)
	}

	if i := vectorArgmax(values); i >= 0 {
		return i
	}

	// Track only the winning block during the reduction. Four independent
	// maxima let the CPU compare several values before any result is needed.
	peak, winner := T(math.Inf(-1)), -1
	for start := 0; start < len(values); {
		end := start + min(argmaxBlockSize, len(values)-start)
		block := values[start:end]
		a, b, c, d := peak, peak, peak, peak
		for len(block) >= 4 {
			a = laneMax(a, block[0])
			b = laneMax(b, block[1])
			c = laneMax(c, block[2])
			d = laneMax(d, block[3])
			block = block[4:]
		}
		value := laneMax(laneMax(a, b), laneMax(c, d))
		for _, v := range block {
			value = laneMax(value, v)
		}
		if value != value {
			value = peak
			for _, v := range values[start:end] {
				if v > value {
					value = v
				}
			}
		}
		if value > peak {
			peak, winner = value, start
		}
		start = end
	}
	if winner < 0 {
		return 0
	}
	end := winner + min(argmaxBlockSize, len(values)-winner)
	return winner + slices.Index(values[winner:end], peak)
}

func laneMax[T float32 | float64](a, b T) T {
	// ARM64 implements Go's NaN-propagating max with one FMAX instruction.
	if runtime.GOARCH == "arm64" {
		return max(a, b)
	}
	if b > a {
		return b
	}
	return a
}

func scalarArgmax[T float32 | float64](values []T) int {
	best, value := 0, T(math.Inf(-1))
	for i, v := range values {
		if v > value {
			best, value = i, v
		}
	}
	return best
}
