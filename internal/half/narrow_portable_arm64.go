//go:build !darwin

package half

func narrowF16Prefix([]uint16, []float32) int   { return 0 }
func tryNativeBF16(*uint16, *float32, int) bool { return false }
