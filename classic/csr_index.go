package classic

import (
	"math"
	"math/bits"
)

// Each posting lists the rows storing a feature. For very wide spaces,
// fold columns into buckets to keep the table proportional to stored
// entries. Collisions can only add candidates to exact verification.
type csrPostings struct {
	mask         int
	offsets, ids []int
}

func indexCSR(x CSR) csrPostings {
	n := len(x.RowPtr) - 1
	size := 1 << bits.Len(uint(min(x.Cols, len(x.Values))))
	p := csrPostings{size - 1, make([]int, size+1), make([]int, len(x.Values))}
	for _, col := range x.ColInd {
		p.offsets[col&p.mask]++
	}
	for i := 1; i < len(p.offsets); i++ {
		p.offsets[i] += p.offsets[i-1]
	}
	for i := n - 1; i >= 0; i-- {
		for _, col := range x.ColInd[x.RowPtr[i]:x.RowPtr[i+1]] {
			b := col & p.mask
			p.offsets[b]--
			p.ids[p.offsets[b]] = i
		}
	}
	return p
}

func (p *csrPostings) list(col int) []int {
	b := col & p.mask
	return p.ids[p.offsets[b]:p.offsets[b+1]]
}

type csrRow struct {
	cols []int
	vals []float64
}

func (x *CSR) row(i int) csrRow {
	lo, hi := x.RowPtr[i], x.RowPtr[i+1]
	return csrRow{x.ColInd[lo:hi], x.Values[lo:hi]}
}

// Merge stored entries in feature order. Above the cutoff the partial
// sum alone is sufficient to reject the candidate.
func csrDistance(x, y csrRow, l1 bool, limit float64) float64 {
	a, b := 0, 0
	var sum float64
	for a < len(x.cols) || b < len(y.cols) {
		var v float64
		switch {
		case b == len(y.cols) || a < len(x.cols) && x.cols[a] < y.cols[b]:
			v = x.vals[a]
			a++
		case a == len(x.cols) || y.cols[b] < x.cols[a]:
			v = -y.vals[b]
			b++
		default:
			v = x.vals[a] - y.vals[b]
			a++
			b++
		}
		if l1 {
			sum += math.Abs(v)
		} else {
			sum += v * v
		}
		if sum > limit {
			break
		}
	}
	return sum
}
