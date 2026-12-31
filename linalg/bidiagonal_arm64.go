//go:build !purego && !race

package linalg

//go:noescape
func bidiagAdd8(dst, src *float64, n int, scale float64)

func bidiagAddPrefix(dst, src []float64, scale float64) int {
	n := len(dst) &^ 7
	if n < 16 {
		return 0
	}
	bidiagAdd8(&dst[0], &src[0], n, scale)
	return n
}

//go:noescape
func bidiagLeft16(a *float64, stride, rows, blocks int, tau float64)

func bidiagLeft(a []float64, stride, rows int, tau float64) int {
	blocks := (rows - 1) / 16
	if blocks > 0 {
		bidiagLeft16(&a[0], stride, rows, blocks, tau)
	}
	return blocks * 16
}

//go:noescape
func bidiagRows(a, v *float64, stride, count, width int, tau float64)

func vectorReflectRows(a []float64, stride, count int, v []float64, tau float64) bool {
	if len(v) < 8 || count == 0 {
		return false
	}
	bidiagRows(&a[0], &v[0], stride, count, len(v), tau)
	return true
}
