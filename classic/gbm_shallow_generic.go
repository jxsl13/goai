//go:build !arm64 || purego || race

package classic

const gbmNativePrefix = false

func gbmScorePrefix(_ []float64, _ [][]float64, _ []gbmShallow, _, _ float64) int { return 0 }
