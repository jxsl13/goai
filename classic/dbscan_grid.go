package classic

import (
	"math"
	"slices"
)

// A compact grid for planar data. Three adjacent columns are contiguous,
// so a query scans at most three spans of points with no hash lookups.
type planeGrid struct {
	width        int
	l1           bool
	cell, offset []int
	points       []planePoint
}
type planePoint struct {
	x, y float64
	id   int
}

func newPlaneGrid(x [][]float64, eps float64) *planeGrid {
	// Bound scaled magnitudes so rounding in cell coordinates is much
	// smaller than the extra cell width. Avoid under/overflow in eps².
	if !(eps >= 0x1p-480 && eps <= 0x1p480) {
		return nil
	}
	scale := 1 / (eps * 1.000001)
	minX, minY, maxX, maxY := x[0][0], x[0][1], x[0][0], x[0][1]
	for _, r := range x {
		minX, maxX = min(minX, r[0]), max(maxX, r[0])
		minY, maxY = min(minY, r[1]), max(maxY, r[1])
	}
	if !(max(math.Abs(minX), math.Abs(maxX), math.Abs(minY), math.Abs(maxY))*scale <= 1e8) {
		return nil
	}
	w, h := int((maxX-minX)*scale)+3, int((maxY-minY)*scale)+3
	if w > 16*len(x)/h {
		return nil
	}
	g := &planeGrid{width: w, cell: make([]int, len(x)), offset: make([]int, w*h+1), points: make([]planePoint, len(x))}
	for i, r := range x {
		c := (1+int((r[1]-minY)*scale))*w + 1 + int((r[0]-minX)*scale)
		g.cell[i] = c
		g.offset[c]++
	}
	for i := 1; i < len(g.offset); i++ {
		g.offset[i] += g.offset[i-1]
	}
	for i, c := range g.cell {
		g.offset[c]--
		g.points[g.offset[c]] = planePoint{x[i][0], x[i][1], i}
	}
	return g
}

func (p planePoint) within(q []float64, limit float64, l1 bool) bool {
	dx, dy := q[0]-p.x, q[1]-p.y
	if l1 {
		return math.Abs(dx)+math.Abs(dy) <= limit
	}
	sq := dx * dx
	sq += dy * dy
	return sq <= limit
}

func (g *planeGrid) core(i int, q []float64, limit float64, left int) bool {
	c := g.cell[i]
	for j := c - g.width; j <= c+g.width; j += g.width {
		for _, p := range g.points[g.offset[j-1]:g.offset[j+2]] {
			if p.within(q, limit, g.l1) {
				left--
				if left == 0 {
					return true
				}
			}
		}
	}
	return false
}

// After counting, each cell only needs to retain points still available
// to the flood fill. Swap claimed points to the end of their cell so even
// dense regions require only linear storage.
func (g *planeGrid) fit(x [][]float64, m *DBSCAN, labels []int, limit float64) {
	g.l1 = m.cfg.metric == DBSCANManhattan
	if g.l1 {
		limit = m.cfg.eps
	}
	parallelBands(len(x), 64, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			m.core[i] = g.core(i, x[i], limit, m.cfg.minSamples)
		}
	})
	end := slices.Clone(g.offset[1:])
	var stack []int
	id := 0
	for i := range labels {
		if labels[i] >= 0 || !m.core[i] {
			continue
		}
		stack = append(stack, i)
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			c := g.cell[cur]
			for r := c - g.width; r <= c+g.width; r += g.width {
				for j := r - 1; j <= r+1; j++ {
					for k := g.offset[j]; k < end[j]; {
						p := g.points[k]
						if !p.within(x[cur], limit, g.l1) {
							k++
							continue
						}
						end[j]--
						g.points[k] = g.points[end[j]]
						labels[p.id] = id
						if p.id != cur && m.core[p.id] {
							stack = append(stack, p.id)
						}
					}
				}
			}
		}
		id++
	}
}
