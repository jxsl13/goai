//go:build !arm64

package half

func widenBF16Prefix[T byte | uint16]([]float32, []T) int { return 0 }
