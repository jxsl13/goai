//go:build !purego && !race

package classic

const cartMaxLevels = 8

//go:noescape
func cartEight(nodes *forestNode, rows *[]float64, labels *int, values *float64, classes *int, depth, count int)

func cartPrefix[T int | float64](t forestTree, depth int, rows [][]float64, out []T, classes []int) int {
	n := len(rows) &^ 7
	for i := 0; i < n; i += 1024 {
		count := min(n-i, 1024)
		switch dst := any(out).(type) {
		case []int:
			cartEight(&t[0], &rows[i], &dst[i], nil, &classes[0], depth, count)
		case []float64:
			cartEight(&t[0], &rows[i], nil, &dst[i], nil, depth, count)
		}
	}
	return n
}
