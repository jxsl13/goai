//go:build !arm64

package nn

func adapterAddPrefix(dst, base, delta []float32, alpha float64) int { return 0 }
func adapterScalePrefix(dst, src []float32, alpha float32) int       { return 0 }
