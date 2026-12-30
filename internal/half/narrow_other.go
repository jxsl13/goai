//go:build !darwin || !arm64

package half

func narrowF16Prefix([]uint16, []float32) int  { return 0 }
func narrowBF16Prefix([]uint16, []float32) int { return 0 }
