//go:build !darwin

package half

func narrowF16Prefix([]uint16, []float32) int   { return 0 }
func tryNativeBF16(*uint16, *float32, int) bool { return false }

// NativeBF16 reports whether native BF16 conversion is enabled.
func NativeBF16() bool { return false }
