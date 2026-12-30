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
	packed       []float64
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
	if len(x) == 4 {
		rbfDistanceBandFourFeatures(values, x, c.rows[:c.left])
	} else {
		svcProducts(values, x, c.rows[:c.left], c.packed, 0, true)
	}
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
	// Keep the panel in sync with the unordered active prefix. A moved
	// row in a partial panel will only be read by the scalar tail.
	if c.packed != nil && pos < c.left&^7 {
		dst := c.packed[(pos&^7)*len(x):]
		for j, v := range c.rows[pos] {
			dst[8*j+pos%8] = v
		}
	}
	c.columns[i] = col
	return col
}

// rbfDistanceBandFourFeatures eliminates loop overhead in small, narrow fits
// while retaining the scalar feature order.
func rbfDistanceBandFourFeatures(dst, x []float64, rows [][]float64) {
	rows = rows[:len(dst)]
	x0, x1, x2, x3 := x[0], x[1], x[2], x[3]
	for i, row := range rows {
		row = row[:4]
		d0, d1, d2, d3 := x0-row[0], x1-row[1], x2-row[2], x3-row[3]
		sum := d0*d0 + d1*d1
		sum += d2 * d2
		sum += d3 * d3
		dst[i] = sum
	}
}
