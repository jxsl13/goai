//go:build !arm64 || purego || race

package classic

func nativeLeaves(_ forestTree, _ []int, _ []float64, _ *[walkBlock]float64) bool { return false }

func nativeLeavesRows(_ forestTree, _ int, _ [][]float64, _ *[walkBlock]float64) bool { return false }

const useRowGroups = false

const maxLevelDepth = 3

// Values accumulate in tree order. For binary forests the leaf
// values are zero or one, so the sum also counts positive votes.
func (f *forest) predictLevels(rows [][]float64, values []float64, labels, classes []int) {
	var votes [64]int
	for i, row := range rows {
		if len(classes) > 2 {
			clear(votes[:len(classes)])
		}
		var sum float64
		for _, root := range f.roots {
			t := f.nodes[root:]
			p := t.cartNext(0, row)
			if f.depth >= 2 {
				p = t.cartNext(p, row)
			}
			if f.depth == 3 {
				p = t.cartNext(p, row)
			}
			v := t[p].value
			if len(classes) > 2 {
				votes[int(v)]++
			} else {
				sum += v
			}
		}
		switch {
		case labels == nil:
			values[i] = sum / float64(len(f.roots))
		case len(classes) > 2:
			labels[i] = classes[mostVotes(votes[:len(classes)])]
		default:
			labels[i] = f.binaryLabel(classes, sum)
		}
	}
}
