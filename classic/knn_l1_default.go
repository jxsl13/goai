//go:build !arm64 || purego

package classic

func newManhattanSearch(_ [][]float64, _ knnConfig) knnSearch { return nil }
