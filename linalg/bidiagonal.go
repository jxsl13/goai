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
	if !diagonalize(d, e, ut, vt) {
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
	clear(v)
	for i := range rows {
		w := a[i*stride]
		row := a[i*stride+1+offset:][:len(v)]
		bidiagAdd(v, row, w)
	}
	for i := range rows {
		w := tau * a[i*stride]
		row := a[i*stride+1+offset:][:len(v)]
		bidiagAdd(row, v, -w)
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
func diagonalize(d, e, ut, vt []float64) bool {
	n := len(d)
	budget := 40 * n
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
			rotateBidiagonal(vt, n, i, c, s)
			r = bidiagLength(u, w)
			if !(r > 0) {
				return false
			}
			c, s = u/r, w/r
			d[i] = r
			e[i], d[i+1] = c*v+s*z, c*z-s*v
			rotateBidiagonal(ut, n, i, c, s)
			if i+1 < hi {
				x, y = e[i], s*e[i+1]
				e[i+1] *= c
			}
		}
	}
	return true
}
