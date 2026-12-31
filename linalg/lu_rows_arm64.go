//go:build !purego && !race

package linalg

import "math"

const (
	luSolveGrain      = 16
	luUpdateThreshold = 1 << 20
	luPacked          = true
)

//go:noescape
func luUpdate4x8(dst, src, weights *float64, stride, count, width, weightStride int)

// Update four independent rows, then handle partial columns in Go.
func luRows4(m []float64, n, start, end, i int) {
	count := min(i, end) - start
	width := (n - end) &^ 7
	luUpdate4x8(&m[i*n+end], &m[start*n+end], &m[i*n+start], n, count, width, n)
	if end+width < n {
		for row := i; row < i+4; row++ {
			subtractRows(m[row*n+end+width:][:n-end-width], m[start*n+end+width:], m[row*n+start:], n, 1, count)
		}
	}
}

// Apply four forward-substitution rows at once with separate matrix
// and right-hand-side strides. The short tail uses the scalar formula.
func (f *LU) forwardTiles(out []float64, cols, lo, hi int) int {
	width := (hi - lo) &^ 7
	if width == 0 {
		return 0
	}
	i := 0
	for ; i+4 <= f.n; i += 4 {
		if i > 0 {
			luUpdate4x8(&out[i*cols+lo], &out[lo], &f.lu[i*f.n], cols, i, width, f.n)
		}
		for r := i; r < i+4; r++ {
			row := out[r*cols+lo : r*cols+hi]
			for j := width; j < len(row); j++ {
				v := row[j]
				for k := range i {
					v -= f.lu[r*f.n+k] * out[k*cols+lo+j]
				}
				row[j] = v
			}
			for k := i; k < r; k++ {
				w := f.lu[r*f.n+k]
				for j, v := range out[k*cols+lo : k*cols+hi] {
					row[j] -= w * v
				}
			}
		}
	}
	return i
}

//go:noescape
func luTranspose4(dst, src *float64, stride, rows, cols int)

//go:noescape
func luDiv8(col *float64, n int, d float64)

func luDivide(col []float64, d float64) {
	n := len(col) &^ 7
	if n > 0 {
		luDiv8(&col[0], n, d)
	}
	for j := n; j < len(col); j++ {
		col[j] /= d
	}
}

func luTranspose(dst, src []float64, n, rows, cols int) {
	r, c := rows&^3, cols&^3
	if r != 0 && c != 0 {
		luTranspose4(&dst[0], &src[0], n, r, c)
	}
	for i := r; i < rows; i++ {
		for j := range cols {
			dst[j*n+i] = src[i*n+j]
		}
	}
	for j := c; j < cols; j++ {
		for i := range r {
			dst[j*n+i] = src[i*n+j]
		}
	}
}

// Transpose the active panel so pivot searches, scaling and elimination
// stream contiguous columns. Mirror every row swap in the scratch panel
// and the full factor, which also owns the permutation and determinant sign.
func (f *LU) factorPanel(start, end int, tmp []float64) bool {
	n, m := f.n, f.lu
	if n-start < luPackMin {
		return f.panelRows(start, end)
	}
	luTranspose(tmp[start:], m[start*n+start:], n, n-start, end-start)
	singular := false
	for base := start; base < end; base += 8 {
		stop := min(base+8, end)
		for k := base; k < stop; k++ {
			col := tmp[(k-start)*n:][:n]
			p, best := k, math.Abs(col[k])
			for i := k + 1; i < n; i++ {
				if x := math.Abs(col[i]); x > best {
					best, p = x, i
				}
			}
			if best == 0 {
				singular = true
				continue
			}
			if p != k {
				f.swap(k, p)
				for j := 0; j < end-start; j++ {
					t := tmp[j*n:][:n]
					t[k], t[p] = t[p], t[k]
				}
			}
			pivot := col[k]
			luDivide(col[k+1:], pivot)
			for j := k + 1; j < stop; j++ {
				t := tmp[(j-start)*n:][:n]
				bidiagAdd(t[k+1:], col[k+1:], -t[k])
			}
		}
		if stop < end {
			updatePackedPanel(tmp[(base-start)*n:], n, base, stop, end, singular)
		}
	}
	luTranspose(m[start*n+start:], tmp[start:], n, end-start, n-start)
	return singular
}

//go:noescape
func luSwap8(a, b *float64, count int)

func luSwapPrefix(a, b []float64) int {
	n := len(a) &^ 7
	if n >= 32 {
		luSwap8(&a[0], &b[0], n)
		return n
	}
	return 0
}

// updatePackedPanel applies the completed pivots [base,stop) to the
// remaining transposed columns. Swaps already cover the whole panel.
// First solve the small triangular system for each column, extending
// the scalar work just enough to leave a multiple of eight rows.
func updatePackedPanel(panel []float64, n, base, stop, end int, singular bool) {
	width := (n - stop) &^ 7
	if singular {
		width = 0
	}
	first := n - width
	for j := stop; j < end; j++ {
		dst := panel[(j-base)*n:][:n]
		limit := first
		if j >= end-(end-stop)%4 {
			limit = n
		}
		for k := base; k < stop; k++ {
			src := panel[(k-base)*n:][:n]
			if src[k] != 0 {
				bidiagAdd(dst[k+1:limit], src[k+1:limit], -dst[k])
			}
		}
	}
	if width == 0 {
		return
	}
	for j := stop; j+4 <= end; j += 4 {
		dst := panel[(j-base)*n:]
		luUpdate4x8(&dst[first], &panel[first], &dst[base], n, stop-base, width, n)
	}
}
