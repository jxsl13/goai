//go:build !purego

package classic

const lloydPacked = true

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
func lloydAddRows(x *float64, rows *[]float64, labels, counts *int, sums *float64, n, d int)

// The assignment loop only emits valid center indices. All rows in x
// are contiguous in the GEMM input, even for separate input slices.
func lloydAccumulate(x []float64, labels, counts []int, sums []float64, d int) {
	if d < 2 || len(labels) == 0 {
		lloydAccumulateScalar(x, labels, counts, sums, d)
		return
	}
	lloydAddRows(&x[0], nil, &labels[0], &counts[0], &sums[0], len(labels), d)
}

func lloydAccumulateRows(x [][]float64, labels, counts []int, sums []float64, d int) {
	lloydAddRows(nil, &x[0], &labels[0], &counts[0], &sums[0], len(labels), d)
}

//go:noescape
func lloydDots4x8(out, a, b, c, d, packed *float64, features, groups int)

func lloydScoreFour(scores []float64, x [][]float64, ids [4]int, packed []float64, centers [][]float64, width int) {
	lloydDots4x8(&scores[0], &x[ids[0]][0], &x[ids[1]][0], &x[ids[2]][0], &x[ids[3]][0], &packed[0], len(centers[0]), width/8)
}

//go:noescape
func lloydTopTwo(out *lloydRanks, scores, norms *float64, width, k int)

//go:noescape
func lloydCluster(dst *float64, rows *[]float64, ids *int, n, d int)

func lloydSumCluster(dst []float64, x [][]float64, ids []int) {
	// Bound each assembly call even if almost all rows share a label.
	for len(ids) > 0 {
		n := min(len(ids), 1024)
		lloydCluster(&dst[0], &x[0], &ids[0], n, len(dst))
		ids = ids[n:]
	}
}

func lloydRankFour(out *lloydRanks, scores, norms []float64, width int) {
	lloydTopTwo(out, &scores[0], &norms[0], width, len(norms))
}

//go:noescape
func lloydBitDots(dst *float64, indices *uint16, packed *float64, count, width int)

//go:noescape
func lloydSparseDots(dst *float64, indices *int, packed *float64, count, width int, values *float64)
