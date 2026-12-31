package linalg

import "math"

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
			v := work[:n-k-1]
			clear(v)
			for i := k; i < n; i++ {
				w := r[i*n+k]
				row := r[i*n+k+1 : (i+1)*n]
				bidiagAdd(v, row, w)
			}
			for i := k; i < n; i++ {
				w := left[k] * r[i*n+k]
				row := r[i*n+k+1 : (i+1)*n]
				bidiagAdd(row, v, -w)
			}
		}
		e[k], right[k] = bidiagonalReflector(r[start+1:], 1, n-k-1)
		if right[k] != 0 {
			v := r[start+1 : (k+1)*n]
			for i := k + 1; i < n; i++ {
				reflectRow(r[i*n+k+1:(i+1)*n], v, right[k])
			}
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
		for i := range n {
			ut[i*n+i], vt[i*n+i] = 1, 1
		}
		// Form the transposed factors in reverse reflector order. Only
		// the trailing square can differ from identity at each step.
		for k := n - 1; k >= 0; k-- {
			if left[k] != 0 {
				v := work[:n-k]
				for j := range v {
					v[j] = r[(k+j)*n+k]
				}
				for i := k; i < n; i++ {
					reflectRow(ut[i*n+k:(i+1)*n], v, left[k])
				}
			}
			if right[k] != 0 {
				v := r[k*n+k+1 : (k+1)*n]
				for i := k + 1; i < n; i++ {
					reflectRow(vt[i*n+k+1:(i+1)*n], v, right[k])
				}
			}
		}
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

func bidiagAdd(dst, src []float64, scale float64) {
	for j := bidiagAddPrefix(dst, src, scale); j < len(dst); j++ {
		dst[j] += scale * src[j]
	}
}

func reflectRow(row, v []float64, tau float64) {
	var b, c, d float64
	j, a := bidiagDotPrefix(row, v)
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
			r := math.Hypot(x, y)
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
			r = math.Hypot(u, w)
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
