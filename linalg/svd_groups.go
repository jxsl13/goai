package linalg

import (
	"math"

	"github.com/jxsl13/goai/internal/parallel"
)

// Columns sharing a nonzero row belong to the same component. Rotating
// within a component cannot introduce overlap with another component.
// Skip the graph construction on dense matrices and keep large connected
// problems on the normal parallel sweep path.
func jacobiGroups(col [][]float64) [][]int {
	n, m := len(col), len(col[0])
	if n < 24 {
		return nil
	}
	dense := true
	for _, c := range col {
		if c[0] == 0 {
			dense = false
			break
		}
	}
	if dense {
		return nil
	}
	parent := make([]int, n)
	sizes := make([]int, n)
	owner := make([]int, m)
	root := func(j int) int {
		for parent[j] != j {
			parent[j] = parent[parent[j]]
			j = parent[j]
		}
		return j
	}
	for j, c := range col {
		parent[j] = j
		sizes[j] = 1
		for i, v := range c {
			if v == 0 {
				continue
			}
			// Leave extreme inputs on the unmodified arithmetic path.
			if !(math.Abs(v) >= 0x1p-200 && math.Abs(v) <= 0x1p200) {
				return nil
			}
			if owner[i] == 0 {
				owner[i] = j + 1
				continue
			}
			a, b := root(owner[i]-1), root(j)
			if a == b {
				continue
			}
			if sizes[a] < sizes[b] {
				a, b = b, a
			}
			parent[b] = a
			sizes[a] += sizes[b]
			if sizes[a] > n/2 {
				return nil
			}
		}
	}
	members := make([][]int, n)
	for j := range n {
		id := root(j)
		if sizes[id] > 1 {
			members[id] = append(members[id], j)
		}
	}
	groups := members[:0]
	for _, g := range members {
		if len(g) > 0 {
			groups = append(groups, g)
		}
	}
	return groups
}

// Keep the original column order and the full vector length in every
// rotation. Singletons need no work. Each group owns disjoint rows of vT.
func rotateGroups(col [][]float64, vT []float64, groups [][]int) bool {
	n := len(col)
	failed := make([]bool, len(groups))
	parallel.Rows(len(groups), func(lo, hi int) {
		for k := lo; k < hi; k++ {
			ids := groups[k]
			sub := make([][]float64, len(ids))
			var vectors [][]float64
			if vT != nil {
				vectors = make([][]float64, len(ids))
			}
			for j, id := range ids {
				sub[j] = col[id]
				if vectors != nil {
					vectors[j] = vT[id*n:][:n]
				}
			}
			work := jacobiSweep{col: sub, vectors: vectors, guard: true}
			for range 100 {
				off := work.block(0, len(ids), 0, len(ids))
				if math.IsInf(off, 1) {
					failed[k] = true
					break
				}
				if off <= jacobiTolerance {
					break
				}
			}
		}
	})
	for _, v := range failed {
		if v {
			return false
		}
	}
	return true
}

// Require a nonzero lower bound on both squared norms before omitting
// cross-group comparisons. Cancellation can invalidate this after a rotation.
func ordinaryColumn(col []float64) bool {
	for _, v := range col {
		if math.Abs(v) >= 0x1p-250 {
			return true
		}
	}
	return false
}
