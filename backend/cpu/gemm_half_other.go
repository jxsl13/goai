//go:build !arm64

package cpu

func halfProductBand(a, b, c []float64, m, k, n int) { gemmF64Band(a, b, c, 0, m, k, n) }
