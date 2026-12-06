package classic

import (
	"math"

	"github.com/jxsl13/goai/internal/simd"
)

// smallRBFCache materializes a column only when SMO selects it. RBF is
// symmetric, so a selected column already contains its entries for future
// columns. Only rows of uncomputed columns need another exponential.
type smallRBFCache struct {
	columns      [][]float64
	rows         [][]float64
	order        []int // uncomputed indices precede the cached indices
	positions    []int // positions of the uncomputed indices within order
	left         int
	values, slab []float64
}

func newSmallRBFCache(x [][]float64) *smallRBFCache {
	n := len(x)
	indices := make([]int, 2*n)
	c := &smallRBFCache{
		columns:   make([][]float64, n),
		rows:      append([][]float64(nil), x...),
		order:     indices[:n:n],
		positions: indices[n:],
		left:      n,
		values:    make([]float64, n),
	}
	for i := range c.order {
		c.order[i], c.positions[i] = i, i
	}
	return c
}

func (c *smallRBFCache) column(i int, x []float64, gamma float64) []float64 {
	if col := c.columns[i]; col != nil {
		return col
	}
	n := len(c.columns)
	if len(c.slab) < n {
		// Separated data often uses only a few columns.
		c.slab = make([]float64, n*min(8, c.left))
	}
	col := c.slab[:n:n]
	c.slab = c.slab[n:]
	for _, j := range c.order[c.left:] {
		col[j] = c.columns[j][i]
	}
	values := c.values[:c.left]
	rbfDistanceBand(values, x, c.rows[:c.left])
	if simd.TryExpScaledF64Exact(values, values, -gamma) {
		for k, j := range c.order[:c.left] {
			col[j] = values[k]
		}
	} else {
		for k, j := range c.order[:c.left] {
			col[j] = math.Exp(-gamma * values[k])
		}
	}
	pos := c.positions[i]
	c.left--
	moved := c.order[c.left]
	c.order[pos], c.order[c.left] = moved, i
	c.positions[moved] = pos
	c.rows[pos], c.rows[c.left] = c.rows[c.left], c.rows[pos]
	c.columns[i] = col
	return col
}
