//go:build !purego && !race

package classic

//go:noescape
func forestWalk(nodes *forestNode, roots *int, row *float64, out *float64, n int, scratch *[walkBlock][2]int, rows *[]float64, root int)

func nativeLeaves(t forestTree, roots []int, row []float64, out *[walkBlock]float64) bool {
	if len(roots) < 8 {
		return false
	}
	var scratch [walkBlock][2]int
	forestWalk(&t[0], &roots[0], &row[0], &out[0], min(len(roots), walkBlock), &scratch, nil, 0)
	return true
}

func nativeLeavesRows(t forestTree, root int, rows [][]float64, out *[walkBlock]float64) bool {
	if len(rows) < 8 {
		return false
	}
	var scratch [walkBlock][2]int
	forestWalk(&t[0], nil, nil, &out[0], min(len(rows), walkBlock), &scratch, &rows[0], root)
	return true
}
