//go:build !purego && !race

package classic

//go:noescape
func queryEqual8(a, b *float64, blocks int) bool

func sameQuery(a, b []float64) bool {
	if &a[0] == &b[0] {
		return true
	}
	n := len(a) &^ 7
	if n > 0 && !queryEqual8(&a[0], &b[0], n/8) {
		return false
	}
	return sameQueryTail(a[n:], b[n:])
}
