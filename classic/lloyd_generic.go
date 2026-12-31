//go:build !arm64 || purego

package classic

const lloydPacked = false

func lloydAssign(labels []int, scores, norms []float64) bool {
	return lloydAssignScalar(labels, scores, norms)
}

func lloydAccumulate(x []float64, labels, counts []int, sums []float64, d int) {
	lloydAccumulateScalar(x, labels, counts, sums, d)
}

func lloydAccumulateRows(x [][]float64, labels, counts []int, sums []float64, d int) {
	for i, c := range labels {
		counts[c]++
		dst := sums[c*d:][:d]
		for j, v := range x[i][:d] {
			dst[j] += v
		}
	}
}

func lloydScoreFour(scores []float64, x [][]float64, ids [4]int, packed []float64, centers [][]float64, width int) {
	for r, id := range ids {
		lloydScores(scores[r*width:][:width], x[id], centers)
	}
}
