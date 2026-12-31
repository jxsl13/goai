//go:build !purego && !race

package classic

//go:noescape
func binaryFour(dst *int32, codes, q *uint64, count, chunks int)

func binaryVectorCounts(dst []int32, codes, q []uint64) int {
	// Each byte holds at most 31*8 set bits before horizontal reduction.
	if len(q) > 62 || len(q) > 1 && len(q)%2 != 0 {
		return 0
	}
	n := len(dst) &^ 3
	for i := 0; i < n; {
		count := min(n-i, 4096)
		binaryFour(&dst[i], &codes[i*len(q)], &q[0], count, len(q)/2)
		i += count
	}
	return n
}

//go:noescape
func packBits16(dst *uint64, src *float64, count int) uint64

func binaryPackPrefix(dst []uint64, row []float64) (int, bool) {
	n := len(row) &^ 63
	if n == 0 {
		return 0, true
	}
	return n / 64, packBits16(&dst[0], &row[0], n) == ^uint64(0)
}
