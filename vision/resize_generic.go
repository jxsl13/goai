//go:build !arm64 || purego

package vision

var nativeResample resampleKernels

func packPrefix(_, _ []byte, _ int) int { return 0 }
