//go:build !(darwin && arm64 && goexperiment.simd)

package classic

func newPackedKNNSearch(_ [][]float64, _ knnConfig) knnSearch { return nil }
