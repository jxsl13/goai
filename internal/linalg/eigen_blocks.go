package linalg

import (
	"cmp"
	"slices"

	"github.com/jxsl13/goai/internal/parallel"
)

// Read the lower triangle directly from either representation. This
// lets partial solves split the problem before allocating n*n scratch.
type eigenInput struct {
	flat []float64
	rows [][]float64
	n    int
}

func (a eigenInput) row(i int) []float64 {
	if a.rows != nil {
		return a.rows[i]
	}
	return a.flat[i*a.n:][:i+1]
}

// Scan upwards. A boundary before row i is valid exactly when no
// row at or below i has a nonzero in columns [0,i). Once a column
// is reached, entries to its right cannot move this boundary left.
// A dense last row normally terminates the search at its first entry.
func (a eigenInput) cuts() []int {
	n := a.n
	var cuts []int
	left := n
	for i := n - 1; i > 0; i-- {
		left = min(left, i)
		for j, v := range a.row(i)[:left] {
			if v != 0 {
				left = j
				break
			}
		}
		if left == i {
			if cuts == nil {
				cuts = make([]int, 0, n+1)
			}
			cuts = append(cuts, i)
		}
		if left == 0 {
			break
		}
	}
	if len(cuts) == 0 {
		return nil
	}
	cuts = append(cuts, 0)
	slices.Reverse(cuts)
	return append(cuts, n)
}

type blockPair struct {
	value  float64
	start  int
	vector []float64
}

// Small blocks use the full QL path. Run it directly so the
// global ordering pass can replace the per-block sorts.
const smallEigenBlock = 48

// No block can contribute more than k of the first k eigenvalues.
// Keep vectors in local coordinates until the global ordering is known.
func (a eigenInput) blocks(k int, cuts []int) ([]float64, [][]float64) {
	n := a.n
	pairs := make([]blockPair, n)
	solve := func(lo, hi int) {
		var scratch []float64
		for b := lo; b < hi; b++ {
			start, end := cuts[b], cuts[b+1]
			m := end - start
			if m == 1 {
				pairs[start] = blockPair{value: a.row(start)[start], start: start}
				continue
			}
			if m <= smallEigenBlock {
				// Each worker reuses the reduction matrix and both diagonals.
				// The local basis must survive until global selection.
				size := m*m + 2*m
				if len(scratch) < size {
					scratch = make([]float64, size)
				}
				z, d, e := scratch[:m*m], scratch[m*m:m*m+m], scratch[m*m+m:size]
				for i := range m {
					copy(z[i*m:][:i+1], a.row(start + i)[start:start+i+1])
				}
				q := tred2(z, m, d, e)
				tql2(q, m, d, e, nil, z)
				for i, v := range d {
					pairs[start+i] = blockPair{v, start, q[i*m:][:m:m]}
				}
				continue
			}
			rows := make([][]float64, m)
			for i := range rows {
				rows[i] = a.row(start + i)[start : start+i+1 : start+i+1]
			}
			vals, vecs := SymEigTop(rows, min(k, m))
			for i, v := range vals {
				pairs[start+i] = blockPair{v, start, vecs[i]}
			}
		}
	}
	if n >= 256 && len(cuts) <= n/2 {
		parallel.Rows(len(cuts)-1, solve)
	} else {
		solve(0, len(cuts)-1)
	}
	// Sort indices to keep vectors and their local offsets together.
	order := make([]int, 0, n)
	for b, start := range cuts[:len(cuts)-1] {
		m := cuts[b+1] - start
		if m > smallEigenBlock {
			m = min(k, m)
		}
		for i := range m {
			order = append(order, start+i)
		}
	}
	slices.SortFunc(order, func(i, j int) int {
		if c := cmp.Compare(pairs[j].value, pairs[i].value); c != 0 {
			return c
		}
		return i - j
	})
	vals := make([]float64, k)
	vecs := make([][]float64, k)
	data := make([]float64, k*n)
	for i, id := range order[:k] {
		p := pairs[id]
		vals[i] = p.value
		row := data[i*n:][:n:n]
		if p.vector == nil {
			row[p.start] = 1
		} else {
			copy(row[p.start:], p.vector)
		}
		vecs[i] = row
	}
	return vals, vecs
}
