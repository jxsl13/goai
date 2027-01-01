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

const useRowGroups = true

//go:noescape
func walkGroup(nodes *forestNode, rows *[]float64, out *float64, count int) bool

func nativeLeavesRows(t forestTree, root int, rows [][]float64, out *[walkBlock]float64) bool {
	n := min(len(rows), walkBlock)
	if n < 8 {
		return false
	}
	if (n == 16 || n >= 28) && walkGroup(&t[root], &rows[0], &out[0], n&^15) {
		// Repeat up to fifteen rows to keep the last group in bounds.
		// Each identical result overwrites a private scratch slot.
		if n%16 == 0 || walkGroup(&t[root], &rows[n-16], &out[n-16], 16) {
			return true
		}
	}
	var scratch [walkBlock][2]int
	forestWalk(&t[0], nil, nil, &out[0], n, &scratch, &rows[0], root)
	return true
}

const maxLevelDepth = 6

//go:noescape
func forestFour(out *[4]float64, rows *[]float64, nodes *forestNode, count, depth int, votes *[4][64]int)

// Sum regression values or binary votes in tree order. Multiclass
// trees instead use four independent histograms of 64 class indices.
func (f *forest) predictLevels(x [][]float64, values []float64, labels, classes []int) {
	var sum [4]float64
	var votes [4][64]int
	var hist *[4][64]int
	if len(classes) > 2 {
		hist = &votes
	}
	for i := 0; i < len(x); i += 4 {
		if hist != nil {
			for j := range votes {
				clear(votes[j][:len(classes)])
			}
		}
		count := min(4, len(x)-i)
		rows := &x[i]
		var tail [4][]float64
		if count < 4 {
			// Supply a validated row for each inactive lane.
			for j := range tail {
				tail[j] = x[i+min(j, count-1)]
			}
			rows = &tail[0]
		}
		forestFour(&sum, rows, &f.nodes[0], len(f.roots), f.depth, hist)
		for j, v := range sum[:count] {
			switch {
			case labels == nil:
				values[i+j] = v / float64(len(f.roots))
			case hist != nil:
				labels[i+j] = classes[mostVotes(votes[j][:len(classes)])]
			default:
				labels[i+j] = f.binaryLabel(classes, v)
			}
		}
	}
}
