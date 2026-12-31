package linalg

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Reduce the square factor to upper bidiagonal form. Below the diagonal
// store the left reflectors and above it the right reflectors. The two
// remaining diagonals live separately so both sets can use a leading 1.
func bidiagonalSVD(r []float64, n int, vectors bool) (col [][]float64, vt, d []float64, ok bool) {
	d = make([]float64, n)
	e := make([]float64, n)
	left, right := make([]float64, n), make([]float64, n)
	work := make([]float64, n)
	for k := range n {
		start := k*n + k
		d[k], left[k] = bidiagonalReflector(r[start:], n, n-k)
		if k+1 == n {
			break
		}
		if left[k] != 0 {
			reflectColumns(r[start:], n, n-k, left[k], work)
		}
		e[k], right[k] = bidiagonalReflector(r[start+1:], 1, n-k-1)
		if right[k] != 0 {
			v := r[start+1 : (k+1)*n]
			reflectRows(r[(k+1)*n+k+1:], n, n-k-1, v, right[k])
		}
	}
	for i, diag := range d {
		if !(math.Abs(diag) <= 0x1p240 && math.Abs(e[i]) <= 0x1p240) {
			return nil, nil, nil, false
		}
	}
	var ut []float64
	if vectors {
		ut = make([]float64, n*n)
		vt = make([]float64, n*n)
		formBidiagonalVectors(r, left, right, ut, vt, work, n)
	}
	if !diagonalize(d, e, ut, vt, r) {
		return nil, nil, nil, false
	}
	if vectors {
		col = make([][]float64, n)
	}
	for i, s := range d {
		if vectors {
			col[i] = ut[i*n:][:n:n]
			for j := range col[i] {
				col[i][j] *= s
			}
		}
		d[i] = math.Abs(s)
	}
	return col, vt, d, true
}

// Each output row applies reflectors in reverse order. Schedule row
// blocks independently, pairing short rows with long rows across U and V.
func formBidiagonalVectors(r, left, right, ut, vt, work []float64, n int) {
	parts := 1
	if n >= 96 {
		parts = min(n/24, runtime.GOMAXPROCS(0), parallel.Workers())
	}
	parallel.Rows(parts, func(lo, hi int) {
		v := work
		if lo != 0 {
			v = make([]float64, n)
		}
		for part := lo; part < hi; part++ {
			first, end := part*n/parts, (part+1)*n/parts
			for i := first; i < end; i++ {
				ut[i*n+i] = 1
				vt[(n-1-i)*(n+1)] = 1
			}
			for k := end - 1; k >= 0; k-- {
				if left[k] == 0 {
					continue
				}
				for j := k; j < n; j++ {
					v[j] = r[j*n+k]
				}
				start := max(k, first)
				reflectRows(ut[start*n+k:], n, end-start, v[k:], left[k])
			}
			for k := n - first - 2; k >= 0; k-- {
				if right[k] == 0 {
					continue
				}
				row := r[k*n+k+1 : (k+1)*n]
				start := max(k+1, n-end)
				reflectRows(vt[start*n+k+1:], n, n-first-start, row, right[k])
			}
		}
	})
}

func bidiagonalReflector(v []float64, stride, n int) (float64, float64) {
	var tail float64
	for i := 1; i < n; i++ {
		x := v[i*stride]
		tail += x * x
	}
	if tail == 0 {
		return v[0], 0
	}
	alpha := -math.Copysign(math.Sqrt(tail+v[0]*v[0]), v[0])
	tau := 1 - v[0]/alpha
	scale := 1 / (v[0] - alpha)
	v[0] = 1
	for i := 1; i < n; i++ {
		v[i*stride] *= scale
	}
	return alpha, tau
}

// The first column holds the reflector. Apply it to the trailing
// columns, processing any columns beyond the vector blocks in Go.
func reflectColumns(a []float64, stride, rows int, tau float64, work []float64) {
	offset := bidiagLeft(a, stride, rows, tau)
	v := work[:rows-1-offset]
	if len(v) == 0 {
		return
	}
	// Keep each partial dot live for four consecutive rows. On portable
	// builds these loops cover the whole trailing matrix.
	clear(v)
	off := 1 + offset
	i := 0
	for ; i+4 <= rows; i += 4 {
		base := a[i*stride:]
		x, y, z, t := base[0], base[stride], base[2*stride], base[3*stride]
		a0, a1 := base[off:][:len(v)], base[stride+off:][:len(v)]
		a2, a3 := base[2*stride+off:][:len(v)], base[3*stride+off:][:len(v)]
		for j, w := range v {
			w += x * a0[j]
			w += y * a1[j]
			w += z * a2[j]
			v[j] = w + t*a3[j]
		}
	}
	for ; i < rows; i++ {
		row := a[i*stride:]
		for j, w := range row[off:][:len(v)] {
			v[j] += w * row[0]
		}
	}
	i = 0
	for ; i+4 <= rows; i += 4 {
		base := a[i*stride:]
		x, y, z, t := tau*base[0], tau*base[stride], tau*base[2*stride], tau*base[3*stride]
		a0, a1 := base[off:][:len(v)], base[stride+off:][:len(v)]
		a2, a3 := base[2*stride+off:][:len(v)], base[3*stride+off:][:len(v)]
		for j, w := range v {
			a0[j] -= x * w
			a1[j] -= y * w
			a2[j] -= z * w
			a3[j] -= t * w
		}
	}
	for ; i < rows; i++ {
		row := a[i*stride:]
		bidiagAdd(row[off:][:len(v)], v, -tau*row[0])
	}
}

func bidiagAdd(dst, src []float64, scale float64) {
	for j := bidiagAddPrefix(dst, src, scale); j < len(dst); j++ {
		dst[j] += scale * src[j]
	}
}

func reflectRows(a []float64, stride, count int, v []float64, tau float64) {
	if vectorReflectRows(a, stride, count, v, tau) {
		return
	}
	for i := range count {
		reflectRow(a[i*stride:][:len(v)], v, tau)
	}
}

func reflectRow(row, v []float64, tau float64) {
	var a, b, c, d float64
	j := 0
	for ; j+4 <= len(row); j += 4 {
		x := (*[4]float64)(row[j:])
		y := (*[4]float64)(v[j:])
		a += x[0] * y[0]
		b += x[1] * y[1]
		c += x[2] * y[2]
		d += x[3] * y[3]
	}
	for ; j < len(row); j++ {
		a += row[j] * v[j]
	}
	scale := ((a + b) + (c + d)) * tau
	bidiagAdd(row, v, -scale)
}

func rotateBidiagonal(data []float64, n, i int, c, s float64) {
	if data == nil {
		return
	}
	a, b := data[i*n:][:n], data[(i+1)*n:][:n]
	for j := rotatePairs(a, b, c, -s); j < n; j++ {
		x, y := a[j], b[j]
		a[j], b[j] = c*x+s*y, c*y-s*x
	}
}

// Avoid scaling in the common range, retaining Hypot for tiny or huge pairs.
func bidiagLength(x, y float64) float64 {
	z := x*x + y*y
	if z >= 0x1p-1022 && z <= math.MaxFloat64 {
		return math.Sqrt(z)
	}
	return math.Hypot(x, y)
}

// Implicit shifted QR on a bidiagonal matrix. Chase one off-band
// element with alternating right and left Givens rotations. The shift
// uses only the trailing two-by-two symmetric block.
func diagonalize(d, e, ut, vt, scratch []float64) bool {
	n := len(d)
	budget := 40 * n
	// Once the basis is built, the reduction workspace can store both
	// sides of the QR sweeps. Values-only callers skip rotation storage.
	var tape svdTape
	if ut != nil && n >= 128 {
		size := len(scratch) / 4 * 2
		tape.left = scratch[:0:size]
		tape.right = scratch[size : size : 2*size]
		tape.sweeps = make([]svdSweep, 0, n)
	}
	for hi := n - 1; hi > 0; {
		lo := hi
		for lo > 0 && math.Abs(e[lo-1]) > 4*f64Eps*(math.Abs(d[lo-1])+math.Abs(d[lo])) {
			lo--
		}
		if lo == hi {
			hi--
			continue
		}
		if budget == 0 {
			return false
		}
		budget--
		a := d[hi-1] * d[hi-1]
		if hi-1 > lo {
			a += e[hi-2] * e[hi-2]
		}
		b := d[hi-1] * e[hi-1]
		mu := d[hi]*d[hi] + e[hi-1]*e[hi-1]
		delta := (a - mu) * .5
		if b != 0 {
			mu -= b * b / (delta + math.Copysign(math.Hypot(delta, b), delta))
		}
		x, y := d[lo]*d[lo]-mu, d[lo]*e[lo]
		if tape.left != nil {
			if len(tape.left)+2*(hi-lo) > cap(tape.left) || len(tape.sweeps) == cap(tape.sweeps) {
				tape.flush(ut, vt, n)
			}
			tape.sweeps = append(tape.sweeps, svdSweep{lo, hi - lo})
		}
		for i := lo; i < hi; i++ {
			r := bidiagLength(x, y)
			if !(r > 0) {
				return false
			}
			c, s := x/r, y/r
			if i != lo {
				e[i-1] = r
			}
			u, v := c*d[i]+s*e[i], c*e[i]-s*d[i]
			w, z := s*d[i+1], c*d[i+1]
			if tape.left != nil {
				tape.right = append(tape.right, c, s)
			} else {
				rotateBidiagonal(vt, n, i, c, s)
			}
			r = bidiagLength(u, w)
			if !(r > 0) {
				return false
			}
			c, s = u/r, w/r
			d[i] = r
			e[i], d[i+1] = c*v+s*z, c*z-s*v
			if tape.left != nil {
				tape.left = append(tape.left, c, s)
			} else {
				rotateBidiagonal(ut, n, i, c, s)
			}
			if i+1 < hi {
				x, y = e[i], s*e[i+1]
				e[i+1] *= c
			}
		}
	}
	tape.flush(ut, vt, n)
	return true
}

type svdSweep struct{ first, count int }
type svdTape struct {
	left, right []float64
	sweeps      []svdSweep
}

// Mutually disjoint column ranges can replay the same rotations independently.
// Within each column, every rotation still observes the original sweep order.
func (t *svdTape) flush(ut, vt []float64, n int) {
	if len(t.sweeps) == 0 {
		return
	}
	const tile = 32
	groups := (n + tile - 1) / tile
	parallel.Rows(2*groups, func(lo, hi int) {
		for group := lo; group < hi; group++ {
			data, pairs := ut, t.left
			if group >= groups {
				data, pairs = vt, t.right
			}
			first := (group % groups) * tile
			width := min(n-first, tile)
			for _, sw := range t.sweeps {
				applySVDSweep(data[sw.first*n+first:], n, width, pairs[:2*sw.count])
				pairs = pairs[2*sw.count:]
			}
		}
	})
	t.left = t.left[:0]
	t.right = t.right[:0]
	t.sweeps = t.sweeps[:0]
}

func applySVDSweep(data []float64, n, width int, pairs []float64) {
	j := sweepPrefix(data, n, width, pairs)
	if j == width {
		return
	}
	// Combine four successive rotations so each intermediate result
	// feeds its successor directly. Explicit rounding keeps the cosine
	// product separate from the multiply-add, as in the direct loop.
	for ; len(pairs) >= 8; pairs = pairs[8:] {
		c0, s0, c1, s1 := pairs[0], pairs[1], pairs[2], pairs[3]
		c2, s2, c3, s3 := pairs[4], pairs[5], pairs[6], pairs[7]
		a, b := data[j:width], data[n+j:n+width]
		c, d := data[2*n+j:2*n+width], data[3*n+j:3*n+width]
		e := data[4*n+j : 4*n+width]
		for k, x := range a {
			y := b[k]
			a[k], x = float64(c0*x)+s0*y, float64(c0*y)-s0*x
			y = c[k]
			b[k], x = float64(c1*x)+s1*y, float64(c1*y)-s1*x
			y = d[k]
			c[k], x = float64(c2*x)+s2*y, float64(c2*y)-s2*x
			y = e[k]
			d[k], e[k] = float64(c3*x)+s3*y, float64(c3*y)-s3*x
		}
		data = data[4*n:]
	}
	for i := 0; i < len(pairs); i += 2 {
		c, s := pairs[i], pairs[i+1]
		a, b := data[j:width], data[n+j:n+width]
		for k, x := range a {
			y := b[k]
			a[k], b[k] = c*x+s*y, c*y-s*x
		}
		data = data[n:]
	}
}
