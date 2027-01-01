//go:build !arm64 || purego || race

package classic

import "math/bits"

func olsPrefix(_ []float64, _ [][]float64, _ []float64, _ float64) int { return 0 }

func olsIntersection(a, b []uint64) int {
	count := 0
	for k, v := range a {
		count += bits.OnesCount64(v & b[k])
	}
	return count
}

func nativeOLSScan(_ *olsRow, _ []float64) bool { return false }
