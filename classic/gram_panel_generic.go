//go:build !arm64 || purego || race

package classic

func tryDenseGram(_ [][]float64, _, _ []float64) ([]float64, int) { return nil, 0 }

func pcaSumPrefix(_ []float64, _ [][]float64) int { return 0 }
