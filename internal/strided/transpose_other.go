//go:build !arm64

package strided

func transposeTile(_, _ []float32, _, _ int) bool { return false }
