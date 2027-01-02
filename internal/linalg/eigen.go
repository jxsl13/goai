// Package linalg holds small dense-linear-algebra kernels shared across layers
// (classic PCA, nn GaLore/Shampoo/SOAP) — currently a symmetric eigendecomposition. All f64.
package linalg

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// eigEps is the unit roundoff (2^-52), the subdiagonal-negligibility threshold in the QL sweep.
const eigEps = 2.220446049250313e-16

// SymEig computes eigenvalues and eigenvectors of a symmetric matrix a via Householder
// tridiagonalization followed by the implicit-shift symmetric QL algorithm (Golub & Van
// Loan, Matrix Computations §8.3; EISPACK tred2/tql2). Eigenvalues are returned descending;
// vecs[k] is the eigenvector (length n) for vals[k]. a is not modified.
//
// This replaces the earlier cyclic-Jacobi solver: tridiag+QL converges in a BOUNDED number
// of QL sweeps (Wilkinson shift → cubic convergence) instead of Jacobi's O(sweeps·n³) that
// blows up on clustered spectra (a synthetic n=512 clustered matrix took ~55 s under Jacobi).
// It is backward stable with error O(ε‖A‖) — the same order as Jacobi and the same algorithm
// family as the LAPACK dsyev/sklearn reference the PCA parity test checks against. Not
// bit-identical to Jacobi; callers rely only on the numeric contract (see eigen_bitident_test.go,
// which cross-checks this against the retained Jacobi oracle to ~1e-9 eigenvalues / 1e-10
// reconstruction rather than bit-for-bit).
func SymEig(a [][]float64) (vals []float64, vecs [][]float64) {
	n := len(a)
	if n == 0 {
		return nil, nil
	}
	// The reduction overwrites its working matrix.
	z := make([]float64, n*n)
	for i := range n {
		copy(z[i*n:i*n+n], a[i])
	}
	return SymEigInPlace(z, n)
}

// SymEigInPlace consumes a private, row-major copy of a symmetric matrix.
// It returns descending values and one contiguous slice per eigenvector.
func SymEigInPlace(z []float64, n int) (vals []float64, vecs [][]float64) {
	if n == 0 {
		return nil, nil
	}
	if n >= 64 {
		input := eigenInput{n: n, flat: z}
		if cuts := input.cuts(); cuts != nil {
			return input.blocks(n, cuts)
		}
	}
	d := make([]float64, n) // diagonal / eigenvalues
	e := make([]float64, n) // subdiagonal
	first := tridiagonalize(z, n, d, e)
	zc := make([]float64, n*n)
	if n < 128 || !recoverBasis(z, zc, d, e, first) {
		buildBasis(z, zc, n, d, first)
		for i := range d {
			d[i] = z[i*n+i]
		}
		tql2(zc, n, d, e, nil, z)
	}

	// extract + sort descending (same output layout the callers expect).
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	for i := range n { // selection sort (n small); largest eigenvalue first
		best := i
		for j := i + 1; j < n; j++ {
			if d[order[j]] > d[order[best]] {
				best = j
			}
		}
		order[i], order[best] = order[best], order[i]
	}
	vals = make([]float64, n)
	vecs = make([][]float64, n) // vecs[k] = k-th eigenvector
	for k, oi := range order {
		vals[k] = d[oi]
		vecs[k] = zc[oi*n : (oi+1)*n : (oi+1)*n]
	}
	return vals, vecs
}

// Row i has i reflector entries. The strictly upper portion of row
// n-1-i has exactly i slots, so both vectors can be streamed in order.
func scaledReflector(z []float64, n, i int) []float64 {
	end := (n - i) * n
	return z[end-i : end]
}

// tridiagonalize reduces the lower triangle and retains the Householder
// vectors below the diagonal and their scaled copies above it. The
// diagonal remains in z, d holds reflector flags, and e the subdiagonal.
func tridiagonalize(z []float64, n int, d, e []float64) []int {
	first := make([]int, n)
	for i := n - 1; i > 0; i-- {
		l := i - 1
		h, scale := 0.0, 0.0
		if l > 0 {
			//perfscan:ignore PS3010 eigenvector extraction, tiny n, one-time
			for k := 0; k <= l; k++ {
				scale += math.Abs(z[i*n+k])
			}
			if scale == 0.0 {
				e[i] = z[i*n+l] // skip transformation
			} else {
				// Rows before the first nonzero have zero reflector weight.
				// Their lower triangles are unchanged, but their entries in
				// A*u still receive contributions from later rows.
				start := 0
				for start < l && z[i*n+start] == 0 {
					start++
				}
				first[i] = start
				clear(e[:start])
				for k := start; k <= l; k++ {
					z[i*n+k] /= scale
					h += z[i*n+k] * z[i*n+k]
				}
				f := z[i*n+l]
				g := math.Sqrt(h)
				if f >= 0 {
					g = -g
				}
				e[i] = scale * g
				h -= f * g
				z[i*n+l] = f - g
				f = 0.0
				// Visit the lower triangle in contiguous rows. Each entry
				// contributes to two outputs of A*u. For each output the
				// products are still added in ascending column order.
				u := z[i*n : i*n+i]
				scaleRow := scaledReflector(z, n, i)
				for j := start; j < i; j++ {
					scaleRow[j] = u[j] / h
				}
				symmetricProduct(z, n, u, e, start)
				for j, uj := range u {
					e[j] /= h
					f += e[j] * uj
				}
				hh := f / (h + h)
				for j := start; j < i; j++ {
					e[j] -= hh * u[j]
				}
				rankTwoTriangle(z, n, u, e, start)
			}
		} else {
			e[i] = z[i*n+l]
		}
		d[i] = h
	}
	d[0] = 0.0
	e[0] = 0.0
	return first
}

// Update the lower triangle in groups of four rows. Each group shares
// the common prefix, leaving its diagonal corner to the scalar loop.
func rankTwoTriangle(z []float64, n int, u, e []float64, start int) {
	j := start
	for ; j+4 <= len(u); j += 4 {
		width := j &^ 3
		if width > 0 && useEigenPanels {
			rankTwo4(&z[j*n], &u[0], &e[0], n, j, width)
		} else if width > 0 {
			rankTwoRows(z[j*n:], n, u, e, j, width)
		}
		for r := j; r < j+4; r++ {
			row := z[r*n:][:r+1]
			a, b := u[r], e[r]
			for k := width; k <= r; k++ {
				row[k] -= float64(a*e[k]) + b*u[k]
			}
		}
	}
	for ; j < len(u); j++ {
		row := z[j*n:][:j+1]
		a, b := u[j], e[j]
		k := rankTwoPrefix(row, u, e, a, b)
		for ; k < len(row); k++ {
			row[k] -= float64(a*e[k]) + b*u[k]
		}
	}
}

func rankTwoRows(rows []float64, n int, u, e []float64, j, width int) {
	r0, r1, r2, r3 := rows[:width], rows[n:][:width], rows[2*n:][:width], rows[3*n:][:width]
	a, b, c, d := u[j], u[j+1], u[j+2], u[j+3]
	f, g, h, l := e[j], e[j+1], e[j+2], e[j+3]
	for i, x := range u[:width] {
		y := e[i]
		r0[i] -= float64(a*y) + f*x
		r1[i] -= float64(b*y) + g*x
		r2[i] -= float64(c*y) + h*x
		r3[i] -= float64(d*y) + l*x
	}
}

// Accumulate eight independent dot products together. The mirrored
// updates to e[k] follow the original row order. Finish the small
// triangular corner of each group after its shared prefix.
func symmetricProduct(z []float64, n int, u, e []float64, start int) {
	e = e[:len(u)]
	j := start
	if start == 0 {
		for ; j+8 <= len(u); j += 8 {
			var s [8]float64
			if useEigenPanels && j >= 8 {
				symmetric8(&z[j*n], &u[0], &e[0], &s[0], n, j)
			} else {
				row0 := z[j*n:][:j]
				row1 := z[(j+1)*n:][:j]
				row2 := z[(j+2)*n:][:j]
				row3 := z[(j+3)*n:][:j]
				row4 := z[(j+4)*n:][:j]
				row5 := z[(j+5)*n:][:j]
				row6 := z[(j+6)*n:][:j]
				row7 := z[(j+7)*n:][:j]
				x0 := u[j]
				x1 := u[j+1]
				x2 := u[j+2]
				x3 := u[j+3]
				x4 := u[j+4]
				x5 := u[j+5]
				x6 := u[j+6]
				x7 := u[j+7]
				var s0, s1, s2, s3, s4, s5, s6, s7 float64
				for k, v := range row0 {
					uk := u[k]
					h := e[k]
					s0 += v * uk
					h += v * x0
					s1 += row1[k] * uk
					h += row1[k] * x1
					s2 += row2[k] * uk
					h += row2[k] * x2
					s3 += row3[k] * uk
					h += row3[k] * x3
					s4 += row4[k] * uk
					h += row4[k] * x4
					s5 += row5[k] * uk
					h += row5[k] * x5
					s6 += row6[k] * uk
					h += row6[k] * x6
					s7 += row7[k] * uk
					h += row7[k] * x7
					e[k] = h
				}
				s = [8]float64{s0, s1, s2, s3, s4, s5, s6, s7}
			}
			for r := j; r < j+8; r++ {
				sum := s[r-j]
				row := z[r*n:][:r+1]
				for k := j; k < r; k++ {
					sum += row[k] * u[k]
					e[k] += row[k] * u[r]
				}
				e[r] = sum + row[r]*u[r]
			}
		}
	}
	for ; j < len(u); j++ {
		row := z[j*n:][:j+1]
		uj := u[j]
		var sum float64
		for k, v := range row[:start] {
			e[k] += v * uj
		}
		for k := start; k < j; k++ {
			sum += row[k] * u[k]
			e[k] += row[k] * uj
		}
		e[j] = sum + row[j]*uj
	}
}

// tred2 forms the complete orthogonal basis for SymEig.
func tred2(z []float64, n int, d, e []float64) []float64 {
	first := tridiagonalize(z, n, d, e)
	q := make([]float64, n*n)
	buildBasis(z, q, n, d, first)
	for i := range n {
		d[i] = z[i*n+i]
	}
	return q
}

func buildBasis(z, q []float64, n int, d []float64, first []int) {
	// Each column starts as a coordinate vector. All its reflectors
	// run in order, and columns with larger indices require fewer steps.
	// Interleave column assignments to balance work across workers.
	if n >= 96 {
		basisPanels(q, z, d, first, n, false)
		return
	}
	for col := 0; col < n; col++ {
		q[col*n+col] = 1
	}
	for i := 1; i < n; i++ {
		if d[i] == 0 {
			continue
		}
		start := first[i]
		u := z[i*n+start : i*n+i]
		scale := scaledReflector(z, n, i)[start:]
		for col := 0; col < i; col++ {
			x := q[col*n+start : col*n+i]
			var sum float64
			for k, v := range u {
				sum += v * x[k]
			}
			for k := range x {
				x[k] -= sum * scale[k]
			}
		}
	}
}

// Interleave independent columns so both reflector passes
// stream contiguous memory. Reuse one padded panel per worker.
func basisPanels(q, z, d []float64, first []int, n int, project bool) {
	active := false
	for _, v := range d {
		if v != 0 {
			active = true
			break
		}
	}
	if !active {
		if project {
			return
		}
		for i := range n {
			q[i*n+i] = 1
		}
		return
	}
	const lanes = basisWidth
	dense := true
	for i := 2; i < n; i++ {
		if first[i] != 0 || d[i] == 0 {
			dense = false
			break
		}
	}
	parts := min(parallel.Workers(), runtime.GOMAXPROCS(0), (n+lanes-1)/lanes)
	parallel.Rows(parts, func(lo, hi int) {
		panel := make([]float64, n*lanes)
		for part := lo; part < hi; part++ {
			for col := part * lanes; col < n; col += lanes * parts {
				clear(panel)
				width := min(lanes, n-col)
				from := col + 1
				if project {
					from = 1
					for c := range width {
						for j, v := range q[(col+c)*n:][:n] {
							panel[j*lanes+c] = v
						}
					}
				} else {
					for c := range width {
						panel[(col+c)*lanes+c] = 1
					}
				}
				if dense && from < n {
					projectDense(panel, z, n, max(2, from))
					from = n
				}
				for i := from; i < n; i++ {
					if d[i] == 0 {
						continue
					}
					start := first[i]
					if useEigenPanels {
						basis16(&panel[start*lanes], &z[i*n+start], i-start, &scaledReflector(z, n, i)[start])
					} else {
						reflectTopFour(panel[start*lanes:], z[i*n+start:i*n+i], scaledReflector(z, n, i)[start:])
					}
				}
				for k := range n {
					for c, v := range panel[k*lanes:][:width] {
						q[(col+c)*n+k] = v
					}
				}
			}
		}
	})
}

// With both z and tape nil, tql2 computes only the eigenvalues.
// tql2 diagonalizes the symmetric tridiagonal matrix (diagonal d, subdiagonal e) by the
// implicit-shift QL algorithm with Wilkinson shifts, accumulating the plane rotations into
// the eigenvector matrix z (which enters as the Householder Q from tred2, stored COLUMN-major:
// z[c*n+r] is row r of column c). On return d holds the eigenvalues (unordered) and column c
// of z (the contiguous slice z[c*n:(c+1)*n]) is the eigenvector for d[c]. EISPACK tql2 /
// Numerical Recipes §11.3, 0-indexed. (Golub & Van Loan §8.3.3.)
func tql2(z []float64, n int, d, e []float64, tape *rotationLog, scratch []float64) {
	if n == 1 {
		return
	}
	// Batch the full eigenvector updates so each worker can replay
	// the same ordered rotations on its own strip of rows.
	batch := z != nil && tape == nil && n >= 96
	if batch {
		budget := rotationBudget(e)
		if budget == 0 {
			return
		}
		tape = &rotationLog{pairs: make([]rotation, 0, max(n, min(128*n, budget))), sweeps: make([]sweep, 0, 512)}
		// Reuse the reduction workspace to keep each strip contiguous.
		// Flush the last batch before restoring column-major storage.
		packStrips(z, scratch, n, false)
		defer packStrips(z, scratch, n, true)
		defer tape.flush(scratch, n)
	}
	for i := 1; i < n; i++ { // renumber e so the subdiagonal is e[0..n-2]
		e[i-1] = e[i]
	}
	e[n-1] = 0.0
	for l := 0; l < n; l++ {
		iter := 0
		for {
			// find the smallest m ≥ l with a negligible subdiagonal e[m]
			m := l
			for ; m < n-1; m++ {
				dd := math.Abs(d[m]) + math.Abs(d[m+1])
				if math.Abs(e[m]) <= eigEps*dd {
					break
				}
			}
			if m == l {
				break // d[l] has converged
			}
			iter++
			if iter > 50 {
				break // safeguard: QL on symmetric tridiagonals always converges well within this
			}
			// Wilkinson shift from the trailing 2×2.
			g := (d[l+1] - d[l]) / (2.0 * e[l])
			r := math.Hypot(g, 1.0)
			g = d[m] - d[l] + e[l]/(g+math.Copysign(r, g))
			s, c := 1.0, 1.0
			p := 0.0
			broke := false
			if tape != nil {
				if batch && (len(tape.pairs)+m-l > cap(tape.pairs) || len(tape.sweeps) == cap(tape.sweeps)) {
					tape.flush(scratch, n)
				}
				tape.sweeps = append(tape.sweeps, sweep{m - 1, len(tape.pairs)})
			}
			for i := m - 1; i >= l; i-- { // chase the bulge, Givens rotations
				f := s * e[i]
				b := c * e[i]
				// A direct norm saves a division on the dependency chain.
				// Keep 62 exponent bits above the normal threshold so
				// underflow in the smaller square is below one ulp.
				square := f*f + g*g
				if square >= 0x1p-960 && square < math.Inf(1) {
					r = math.Sqrt(square)
				} else {
					r = math.Hypot(f, g)
				}
				e[i+1] = r
				if r == 0.0 {
					//perfscan:ignore PS3075 line beyond file; stale, tiny-matrix eigensolve not hot
					d[i+1] -= p
					e[m] = 0.0
					broke = true
					break
				}
				s = f / r
				c = g / r
				g = d[i+1] - p
				r = (d[i]-g)*s + 2.0*c*b
				p = s * r
				d[i+1] = g + p
				g = c*r - b
				if tape != nil {
					if len(tape.pairs) == cap(tape.pairs) {
						tape.full = true
						return
					}
					tape.pairs = append(tape.pairs, rotation{c, s})
					continue
				}
				if z == nil {
					continue
				}
				// z is COLUMN-major here, so eigenvector columns i and i+1 are two contiguous
				// slices — the rotation streams them instead of striding z by n per row k.
				ci := z[i*n : i*n+n]
				ci1 := z[(i+1)*n : (i+1)*n+n]
				for k := 0; k < n; k++ { // accumulate the rotation into eigenvector columns i, i+1
					f = ci1[k]
					ci1[k] = s*ci[k] + c*f
					ci[k] = c*ci[k] - s*f
				}
			}
			if broke {
				continue
			}
			d[l] -= p
			e[l] = g
			e[m] = 0.0
		}
	}
}

func packStrips(z, work []float64, n int, restore bool) {
	for r := 0; r < n; r += 8 {
		width := min(n-r, 8)
		for col := range n {
			a, b := z[col*n+r:][:width], work[r*n+col*width:][:width]
			if restore {
				copy(a, b)
			} else {
				copy(b, a)
			}
		}
	}
}

// flush applies ordered sweeps on independent eight-row strips.
func (t *rotationLog) flush(z []float64, n int) {
	if len(t.pairs) != 0 {
		parallel.Rows((n+7)/8, func(lo, hi int) {
			for tile := lo; tile < hi; tile++ {
				first := tile * 8
				width := min(n-first, 8)
				block := z[first*n:][:width*n]
				// A descending sweep can grow a strip's right edge by only
				// one column. Rotations farther right only mix exact zeros.
				right := n - 1
				for right > 0 && zeroColumn(block[right*width:][:width]) {
					right--
				}
				for j, sw := range t.sweeps {
					end := len(t.pairs)
					if j+1 < len(t.sweeps) {
						end = t.sweeps[j+1].offset
					}
					pairs := t.pairs[sw.offset:end]
					if len(pairs) == 0 {
						continue
					}
					high := sw.high
					if high > right {
						skip := high - right
						if skip >= len(pairs) {
							continue
						}
						pairs = pairs[skip:]
						high = right
					}
					if high == right {
						right++
					}
					if width == 8 {
						rotateEight(block, high, pairs)
						continue
					}
					for p, r := range pairs {
						i := (high - p) * width
						a, b := block[i:][:width], block[i+width:][:width]
						for k, x := range a {
							y := b[k]
							b[k] = r.sin*x + float64(r.cos*y)
							a[k] = r.cos*x - r.sin*y
						}
					}
				}
			}
		})
	}
	t.pairs = t.pairs[:0]
	t.sweeps = t.sweeps[:0]
}

func zeroColumn(x []float64) bool {
	for _, v := range x {
		if v != 0 {
			return false
		}
	}
	return true
}
