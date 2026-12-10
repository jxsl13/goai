//go:build !darwin || !arm64

package half

func widenF16Prefix([]float32, []uint16) int { return 0 }
