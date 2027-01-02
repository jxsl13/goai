//go:build !purego && !race

package classic

//go:noescape
func lloydCSRAdd(sums *float64, counts, labels *int, changed *bool, offsets, cols *int, values *float64, n, d int)

func (p *indexedLloyd) accumulateCSR(labels, counts []int, sums []float64) bool {
	x := p.csr
	if p.owner != nil || len(labels) == 0 || len(x.Values) == 0 {
		return false
	}
	// Bound nonpreemptible work by rows and entries. Offsets stay
	// relative to the original slices even after advancing lo.
	for lo := 0; lo < len(labels); {
		hi := lo + min(1<<15, len(labels)-lo)
		for hi > lo+1 && x.RowPtr[hi]-x.RowPtr[lo] > 1<<18 {
			hi = lo + (hi-lo)/2
		}
		if x.RowPtr[hi]-x.RowPtr[lo] > 1<<18 {
			// A single exceptionally wide row stays preemptible.
			c := labels[lo]
			if p.changed[c] {
				counts[c]++
				dst := sums[c*x.Cols:][:x.Cols]
				for j := x.RowPtr[lo]; j < x.RowPtr[hi]; j++ {
					dst[x.ColInd[j]] += x.Values[j]
				}
			}
		} else {
			lloydCSRAdd(&sums[0], &counts[0], &labels[lo], &p.changed[0], &x.RowPtr[lo], &x.ColInd[0], &x.Values[0], hi-lo, x.Cols)
		}
		lo = hi
	}
	return true
}
