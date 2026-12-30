//go:build !arm64 || purego || race

package linalg

func rotatePairs(_, _ []float64, _, _ float64) int { return 0 }
