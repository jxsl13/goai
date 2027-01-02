//go:build !darwin || !arm64

package cpu

func (op halfBinary) vector(dst, a, b []uint16) int { return 0 }

func (op halfBinary) channelRows(dst, x, s []uint16, cols int) bool { return false }
