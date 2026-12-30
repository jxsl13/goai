//go:build !purego

package classic

//go:noescape
func lloydAssign4(labels *int, scores, norms *float64, blocks, k int) uint64

func lloydAssign(labels []int, scores, norms []float64) bool {
	k := len(norms)
	n := len(labels) &^ 3
	if n == 0 || k < 2 {
		return lloydAssignScalar(labels, scores, norms)
	}
	changed := lloydAssign4(&labels[0], &scores[0], &norms[0], n/4, k)
	return lloydAssignScalar(labels[n:], scores[n*k:], norms) || changed != 0
}

//go:noescape
func lloydAddRows(x *float64, labels, counts *int, sums *float64, n, d int)

// The assignment loop only emits valid center indices. All rows in x
// are contiguous in the GEMM input, even for separate input slices.
func lloydAccumulate(x []float64, labels, counts []int, sums []float64, d int) {
	if d < 2 || len(labels) == 0 {
		lloydAccumulateScalar(x, labels, counts, sums, d)
		return
	}
	lloydAddRows(&x[0], &labels[0], &counts[0], &sums[0], len(labels), d)
}
