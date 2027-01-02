package classic

import (
	"math"
	"math/bits"
	"sync"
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

// Copy values in posting order for a collision-free column index.
// Posting IDs are in training order. Use the offsets as cursors during
// construction and restore them before publishing the index.
func (p csrPostings) fillValues(x CSR, posted []float64) {
	for j, col := range x.ColInd {
		posted[p.offsets[col]] = x.Values[j]
		p.offsets[col]++
	}
	copy(p.offsets[1:], p.offsets)
	p.offsets[0] = 0
}

// Twice this term is subtracted from the sum of the two norms.
func sharedCost(u, v float64, l1 bool) float64 {
	if !l1 {
		return u * v
	}
	if math.Signbit(u) != math.Signbit(v) {
		return 0
	}
	return min(math.Abs(u), math.Abs(v))
}

// Only row headers are pooled. Never retain caller-owned values.
type csrRowView struct {
	rows [][]float64
}

var fullViewPool sync.Pool

// fullView requires a validated matrix with every coordinate stored.
func (x CSR) fullView() *csrRowView {
	n, d := len(x.RowPtr)-1, x.Cols
	v, _ := fullViewPool.Get().(*csrRowView)
	if v == nil {
		v = new(csrRowView)
	}
	if cap(v.rows) < n {
		v.rows = make([][]float64, n)
	}
	v.rows = v.rows[:n]
	for i := range v.rows {
		v.rows[i] = x.Values[i*d:][:d:d]
	}
	return v
}

func (v *csrRowView) release() {
	if cap(v.rows) <= 1<<16 {
		clear(v.rows)
		fullViewPool.Put(v)
	}
}
