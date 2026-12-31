//go:build !arm64 || purego || race

package rl

func gaePrefix(_, _, _, _ []float64, _ []bool, _, end int, _, _ float64) int { return end }
func discountPrefix(_, _ []float64, _, end int, _ float64) int               { return end }
