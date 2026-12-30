//go:build !arm64 || purego || race

package linalg

func rotateEight(_ []float64, _ int, _ []rotation) bool { return false }

func rankTwoPrefix(_, _, _ []float64, _, _ float64) int { return 0 }
