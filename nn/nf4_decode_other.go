//go:build !arm64

package nn

func decodeNF4BlocksF32([]float32, []byte, []float64) bool { return false }
