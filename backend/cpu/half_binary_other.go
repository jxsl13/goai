//go:build !darwin || !arm64

package cpu

func (op halfBinary) vector(dst, a, b []uint16) int { return 0 }
