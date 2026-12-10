//go:build !darwin || !arm64

package half

func widenF16Prefix[T byte | uint16]([]float32, []T) int { return 0 }
