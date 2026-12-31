//go:build !arm64 || purego || race

package linalg

func bidiagAddPrefix(_, _ []float64, _ float64) int { return 0 }

func bidiagLeft(_ []float64, _, _ int, _ float64) int { return 0 }

func vectorReflectRows(_ []float64, _, _ int, _ []float64, _ float64) bool { return false }
