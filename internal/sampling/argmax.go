package sampling

import (
	"runtime"
	"slices"
)

// Argmax returns the first index with the greatest logit. An empty row or
// a NaN in the first position selects token zero. Later NaNs are ignored.
func Argmax[T float32 | float64](logits []T) int {
	const blockSize = 128
	if len(logits) < blockSize {
		return scalarArgmax(logits)
	}

	// Track only the winning block during the reduction. Four independent
	// maxima let the CPU compare several logits before any result is needed.
	peak, winner := logits[0], 0
	for start := 0; start < len(logits); {
		end := start + min(blockSize, len(logits)-start)
		block := logits[start:end]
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
			return scalarArgmax(logits)
		}
		if value > peak {
			peak, winner = value, start
		}
		start = end
	}
	end := winner + min(blockSize, len(logits)-winner)
	return winner + slices.Index(logits[winner:end], peak)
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

func scalarArgmax[T float32 | float64](logits []T) int {
	if len(logits) == 0 {
		return 0
	}
	best, value := 0, logits[0]
	for i, v := range logits[1:] {
		if v > value {
			best, value = i+1, v
		}
	}
	return best
}
