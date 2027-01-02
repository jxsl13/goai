//go:build !purego && !race

package classic

//go:noescape
func knnShortMerge(a, b *int, x, y *float64, n, m int, l1 bool) float64

func knnShortCost(x, y csrRow, l1 bool) float64 {
	return knnShortMerge(&x.cols[0], &y.cols[0], &x.vals[0], &y.vals[0], len(x.cols), len(y.cols), l1)
}
