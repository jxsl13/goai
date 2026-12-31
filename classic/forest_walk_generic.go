//go:build !arm64 || purego || race

package classic

func nativeLeaves(_ forestTree, _ []int, _ []float64, _ *[walkBlock]float64) bool { return false }

func nativeLeavesRows(_ forestTree, _ int, _ [][]float64, _ *[walkBlock]float64) bool { return false }
