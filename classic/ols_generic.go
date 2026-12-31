//go:build !arm64 || purego || race

package classic

func olsPrefix(_ []float64, _ [][]float64, _ []float64, _ float64) int { return 0 }
