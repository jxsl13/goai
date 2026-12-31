//go:build !arm64 || purego || race

package classic

func binaryVectorCounts(_ []int32, _, _ []uint64) int { return 0 }

func binaryPackPrefix(_ []uint64, _ []float64) (int, bool) { return 0, true }
