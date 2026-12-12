//go:build !arm64

package fmath

func vectorArgmax[T float32 | float64](_ []T) int { return -1 }
