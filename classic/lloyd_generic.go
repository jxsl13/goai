//go:build !arm64 || purego

package classic

func lloydAssign(labels []int, scores, norms []float64) bool {
	return lloydAssignScalar(labels, scores, norms)
}

func lloydAccumulate(x []float64, labels, counts []int, sums []float64, d int) {
	lloydAccumulateScalar(x, labels, counts, sums, d)
}
