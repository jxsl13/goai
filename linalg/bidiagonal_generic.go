//go:build !arm64 || purego || race

package linalg

func bidiagDotPrefix(_, _ []float64) (int, float64) { return 0, 0 }
func bidiagAddPrefix(_, _ []float64, _ float64) int { return 0 }
