//go:build !darwin || !arm64 || !cgo

package cpuactivation

// Conv4SiLUPrefix writes the vectorized prefix of the four-tap channel range [first,last) and returns the number of channels processed.
func Conv4SiLUPrefix(_, _, _, _ []float32, _, _, _ int) int { return 0 }

// MultiplySiLUPrefix multiplies the output prefix by float32 SiLU values and returns the number of elements processed.
func MultiplySiLUPrefix(_, _ []float32) int { return 0 }
