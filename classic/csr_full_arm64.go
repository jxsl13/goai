//go:build !purego && !race

package classic

//go:noescape
func csrFullFinite(cols *int, values *float64, n, d int) bool

// Called after checkShape. Check exact divisibility before reading n*d
// elements. Fall through to the scalar validator for detailed errors.
func (x CSR) validFullRows() bool {
	n, d := len(x.RowPtr)-1, x.Cols
	if n <= 0 || d < 8 || d%8 != 0 || len(x.Values)/n != d || len(x.Values)%n != 0 {
		return false
	}
	for i, off := range x.RowPtr {
		if off != i*d {
			return false
		}
	}
	return csrFullFinite(&x.ColInd[0], &x.Values[0], n, d)
}
