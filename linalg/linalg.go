// Package linalg provides gonum/numpy-style dense linear algebra over rank-2 tensors: an LU (lower–upper triangular factorization)
// factorization with partial pivoting (P·A = L·U) and the derived determinant, linear solve, and
// matrix inverse. The algorithms are the standard textbook ones (Golub & Van Loan, "Matrix
// Computations", §3.2 LU/GEPP and §3.4 determinant; LAPACK (the standard Fortran linear-algebra library) dgetrf/dgetrs/dgetri), §R115. Everything
// is computed in f64 and results are fresh f64 tensors.
//
// In plain terms: classic linear algebra — solving equation systems, factorizing matrices, finding eigenvalues — on the library's tensors.
//
// Further reading: Golub & Van Loan, "Matrix Computations" (4th ed.), and Trefethen & Bau, "Numerical Linear Algebra" — the standard references for every routine here.
package linalg

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// LU is a partial-pivoting LU factorization P·A = L·U of a square matrix: L is unit-lower-triangular
// (implicit 1s on the diagonal), U is upper-triangular, and P is a row permutation. L and U are
// packed into a single n×n array (L below the diagonal, U on and above). Reuse it to solve several
// right-hand sides or to get the determinant without refactoring.
type LU struct {
	lu    []float64 // packed L (strictly-lower, unit) + U (upper), FLAT row-major n×n (lu[i*n+j])
	piv   []int     // row permutation: row i of P·A is original row piv[i]
	first []int     // earliest possible L entry per row after banded pivoting
	upper int       // upper bandwidth including fill
	sign  float64   // (−1)^(#row swaps), for the determinant
	n     int
}

// Factor computes the partial-pivoting LU factorization of the square matrix a (right-looking
// Doolittle: at each column pick the max-|·| pivot, swap, then eliminate). It succeeds even for a
// singular matrix — the singularity then surfaces as Det()==0 and an error from Solve/Inverse.
func Factor(a *tensor.Tensor) (*LU, error) {
	n, err := squareN(a)
	if err != nil {
		return nil, err
	}
	return factorLU(a, n, true), nil
}

func factorLU(a *tensor.Tensor, n int, tryBand bool) *LU {
	f := &LU{n: n, sign: 1, piv: make([]int, n), lu: make([]float64, n*n), upper: n - 1}
	for i := range f.piv {
		f.piv[i] = i
	}
	st := a.Strides()
	switch a.Dtype() {
	case tensor.F64:
		src := a.Storage().F64()
		if a.IsContiguous() {
			copy(f.lu, src[a.Offset():])
		} else {
			strided.GatherMatrix(f.lu, src, n, n, n, st[0], st[1], a.Offset())
		}
	case tensor.F32:
		strided.GatherMatrix(f.lu, a.Storage().F32(), n, n, n, st[0], st[1], a.Offset())
	default:
		for i := range n {
			for j := range n {
				f.lu[i*n+j] = a.AtF64(i, j)
			}
		}
	}
	if tryBand {
		if lower, upper, ok := luBand(f.lu, n); ok {
			if f.factorBand(lower, upper) {
				return f
			}
			// Replay without skipping zero products if elimination overflowed.
			return factorLU(a, n, false)
		}
	}
	f.factorDense()
	return f
}

// A pivot can move an original row up by at most the lower bandwidth.
// Stop scanning as soon as the possible fill no longer favors a band solve.
func luBand(data []float64, n int) (int, int, bool) {
	if n < 16 {
		return 0, 0, false
	}
	lower, upper := 0, 0
	for i := range n {
		row := data[i*n:][:n]
		if i-lower > 0 && !zeroSpan(row[:i-lower]) {
			for j := 0; j < i-lower; j++ {
				if row[j] != 0 {
					lower = i - j
					break
				}
			}
		}
		if i+upper+1 < n && !zeroSpan(row[i+upper+1:]) {
			for j := n - 1; j > i+upper; j-- {
				if row[j] != 0 {
					upper = j - i
					break
				}
			}
		}
		if lower+upper > n/3 {
			return 0, 0, false
		}
		for _, v := range row[max(0, i-lower):min(n, i+upper+1)] {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return 0, 0, false
			}
		}
	}
	return lower, upper, true
}

func (f *LU) pivot(k, stop int) bool {
	n, m := f.n, f.lu
	p := k
	best := math.Abs(m[k*n+k])
	for i := k + 1; i < stop; i++ {
		if v := math.Abs(m[i*n+k]); v > best {
			p, best = i, v
		}
	}
	if best == 0 {
		return false
	}
	if p != k {
		f.swap(k, p)
	}
	return true
}

func (f *LU) swap(k, p int) {
	m, n := f.lu, f.n
	a, b := m[k*n:][:n], m[p*n:][:n]
	for j := luSwapPrefix(a, b); j < n; j++ {
		a[j], b[j] = b[j], a[j]
	}
	f.piv[k], f.piv[p] = f.piv[p], f.piv[k]
	if f.first != nil {
		f.first[k], f.first[p] = f.first[p], f.first[k]
	}
	f.sign = -f.sign
}

func (f *LU) factorBand(lower, upper int) bool {
	n := f.n
	f.upper = lower + upper
	// Previously stored multipliers can move below the original
	// band during pivoting. Keep their starting positions with the rows.
	f.first = make([]int, n)
	for i := range f.first {
		f.first[i] = i
	}
	for k := range n {
		stop := min(n, k+lower+1)
		if !f.pivot(k, stop) {
			continue
		}
		pivot := f.lu[k*n:][:n]
		for i := k + 1; i < stop; i++ {
			row := f.lu[i*n:][:n]
			mult := row[k] / pivot[k]
			row[k] = mult
			f.first[i] = min(f.first[i], k)
			for j := k + 1; j < min(n, k+f.upper+1); j++ {
				row[j] -= mult * pivot[j]
				if !(math.Abs(row[j]) < math.Inf(1)) {
					return false
				}
			}
		}
	}
	return true
}

func (f *LU) panelRows(start, end int) bool {
	n, m := f.n, f.lu
	singular := false
	for k := start; k < end; k++ {
		if !f.pivot(k, n) {
			singular = true
			continue
		}
		pivot := m[k*n:][:end]
		for i := k + 1; i < n; i++ {
			row := m[i*n:][:end]
			mult := row[k] / pivot[k]
			row[k] = mult
			for j := k + 1; j < end; j++ {
				row[j] -= mult * pivot[j]
			}
		}
	}
	return singular
}

// A packed 32-column panel pays for its transpose on larger matrices.
const luPackMin = 128

// Factor a panel with full row swaps. Apply the panel's eliminations
// to the remaining columns only after all its pivots are known. Each
// destination entry still receives its subtractions in increasing k.
func (f *LU) factorDense() {
	block := 16
	var scratch []float64
	if luPacked && f.n >= luPackMin {
		block = 32
		scratch = make([]float64, block*f.n)
	}
	n, m := f.n, f.lu
	for start := 0; start < n; start += block {
		if luPacked && n-start < luPackMin {
			block = 8
		}
		end := min(n, start+block)
		singular := f.factorPanel(start, end, scratch)
		if end == n {
			break
		}
		update := func(i, stop int) {
			dst := m[i*n+end:][:n-end]
			weights := m[i*n+start : i*n+stop]
			if singular {
				for j, w := range weights {
					k := j + start
					if m[k*n+k] == 0 {
						continue
					}
					for c, v := range m[k*n+end:][:n-end] {
						dst[c] -= w * v
					}
				}
				return
			}
			subtractRows(dst, m[start*n+end:], weights, n, 1, stop-start)
		}
		// Solve the top rows of U from completed groups, then apply
		// the dependencies inside each group in increasing pivot order.
		i := start
		if !singular && n-end >= 8 && luPacked {
			for ; i+4 <= end; i += 4 {
				if i > start {
					luRows4(m, n, start, end, i)
				}
				for r := i + 1; r < i+4; r++ {
					dst := m[r*n+end:][:n-end]
					for k := i; k < r; k++ {
						bidiagAdd(dst, m[k*n+end:][:n-end], -m[r*n+k])
					}
				}
			}
		}
		for r := max(i, start+1); r < end; r++ {
			update(r, r)
		}
		run := func(lo, hi int) {
			i := end + lo
			if !singular && n-end >= 8 {
				for ; i+4 <= end+hi; i += 4 {
					luRows4(m, n, start, end, i)
				}
			}
			for ; i < end+hi; i++ {
				update(i, end)
			}
		}
		if (n-end)*(n-end)*block >= luUpdateThreshold {
			// Assign complete groups of four. Only the last worker has a tail.
			parallel.Rows((n-end+3)/4, func(lo, hi int) { run(lo*4, min(n-end, hi*4)) })
		} else {
			run(0, n-end)
		}
	}
}

// Det returns the determinant det(A) = sign · Π_k U[k,k] (the permutation sign times the product of
// the U diagonal). It is 0 exactly when A is singular.
func (f *LU) Det() float64 {
	d := f.sign
	n := f.n
	for k := range n {
		d *= f.lu[k*n+k]
	}
	return d
}

// Solve solves A·X = B for X, where B is a right-hand-side vector [n] or matrix [n,k]. It applies the
// row permutation to B, then forward-substitution (L·Y = P·B) and back-substitution (U·X = Y).
// Returns an error if A is singular (a zero on the U diagonal).
func (f *LU) Solve(b *tensor.Tensor) (*tensor.Tensor, error) {
	n := f.n
	if b.Ndim() < 1 || b.Ndim() > 2 || b.Shape()[0] != n {
		return nil, fmt.Errorf("linalg: Solve rhs must be [%d] or [%d,k], got %v", n, n, b.Shape())
	}
	return f.solve(b)
}

func (f *LU) solve(b *tensor.Tensor) (*tensor.Tensor, error) {
	n := f.n
	for k := range n {
		if f.lu[k*n+k] == 0 {
			return nil, fmt.Errorf("linalg: Solve of a singular matrix (zero pivot at %d)", k)
		}
	}
	cols := n
	shape := tensor.Shape{n, n}
	if b != nil {
		shape = b.Shape()
		cols = 1
		if b.Ndim() == 2 {
			cols = shape[1]
		}
	}
	result := tensor.New(tensor.F64, shape)
	if cols == 0 {
		return result, nil
	}
	out := result.Storage().F64()
	// Seed P·B directly in the output, including the implicit identity
	// for Inverse. Forward and back substitution then reuse these rows.
	if b == nil {
		for i, p := range f.piv {
			out[i*n+p] = 1
		}
	} else if b.Ndim() == 1 {
		for i, p := range f.piv {
			out[i] = b.AtF64(p)
		}
	} else if b.Dtype() == tensor.F64 && b.Strides()[1] == 1 {
		src := b.Storage().F64()[b.Offset():]
		for i, p := range f.piv {
			copy(out[i*cols:][:cols], src[p*b.Strides()[0]:][:cols])
		}
	} else {
		for i, p := range f.piv {
			for c := range cols {
				out[i*cols+c] = b.AtF64(p, c)
			}
		}
	}
	f.substitute(out, cols)
	if f.first != nil {
		for _, x := range out {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				// Include zero times infinity in the same order as dense substitution.
				dense := *f
				dense.first = nil
				dense.upper = n - 1
				return dense.solve(b)
			}
		}
	}
	return result, nil
}

func (f *LU) substitute(out []float64, cols int) {
	n := f.n
	if cols == 1 {
		i := 0
		if f.first == nil && n >= 32 {
			i = f.forwardColumn(out, 1)
		}
		for ; i < n; i++ {
			start := 0
			if f.first != nil {
				start = f.first[i]
			}
			s := out[i]
			for j := start; j < i; j++ {
				s -= f.lu[i*n+j] * out[j]
			}
			out[i] = s
		}
		for i := n - 1; i >= 0; i-- {
			s := out[i]
			for j := i + 1; j < min(n, i+f.upper+1); j++ {
				s -= f.lu[i*n+j] * out[j]
			}
			out[i] = s / f.lu[i*n+i]
		}
		return
	}
	run := func(lo, hi int) {
		i := 0
		if f.first == nil && n >= 32 {
			if hi-lo <= 3 {
				for j := lo; j < hi; j++ {
					i = f.forwardColumn(out[j:], cols)
				}
			} else {
				i = f.forwardTiles(out, cols, lo, hi)
			}
		}
		for ; i < n; i++ {
			start := 0
			if f.first != nil {
				start = f.first[i]
			}
			if start < i {
				subtractRows(out[i*cols+lo:i*cols+hi], out[start*cols+lo:], f.lu[i*n+start:], cols, 1, i-start)
			}
		}
		for i := n - 1; i >= 0; i-- {
			row := out[i*cols+lo : i*cols+hi]
			if count := min(f.upper, n-i-1); count > 0 {
				subtractRows(row, out[(i+1)*cols+lo:], f.lu[i*n+i+1:], cols, 1, count)
			}
			d := f.lu[i*n+i]
			for j := range row {
				row[j] /= d
			}
		}
	}
	// Match the worker bands to the independent accumulators available.
	if cols > luSolveGrain && n*(f.upper+1)*cols >= 1<<16 {
		parallel.Rows((cols+luSolveGrain-1)/luSolveGrain, func(lo, hi int) { run(lo*luSolveGrain, min(cols, hi*luSolveGrain)) })
	} else {
		run(0, cols)
	}
}

// Inverse returns A⁻¹ by solving A·X = I with the existing factorization (one LU + n substitutions).
// Errors if A is singular. (Prefer Solve when you only need A⁻¹·b; the explicit inverse is for when
// the inverse itself is wanted.)
func (f *LU) Inverse() (*tensor.Tensor, error) {
	return f.solve(nil)
}

// Solve solves A·X = B in one shot (Factor then Solve). B is a vector [n] or matrix [n,k].
func Solve(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	f, err := Factor(a)
	if err != nil {
		return nil, err
	}
	return f.Solve(b)
}

// Inverse returns the inverse of the square matrix a (Factor then Inverse).
func Inverse(a *tensor.Tensor) (*tensor.Tensor, error) {
	f, err := Factor(a)
	if err != nil {
		return nil, err
	}
	return f.Inverse()
}

// Det returns the determinant of the square matrix a (Factor then Det).
func Det(a *tensor.Tensor) (float64, error) {
	f, err := Factor(a)
	if err != nil {
		return 0, err
	}
	return f.Det(), nil
}

// squareN validates that a is a rank-2 square matrix and returns its size.
func squareN(a *tensor.Tensor) (int, error) {
	if a.Ndim() != 2 || a.Shape()[0] != a.Shape()[1] {
		return 0, fmt.Errorf("linalg: expected a square rank-2 matrix, got %v", a.Shape())
	}
	if a.Shape()[0] == 0 {
		return 0, fmt.Errorf("linalg: empty matrix")
	}
	return a.Shape()[0], nil
}

// Forward substitution can update four rows from the same completed
// prefix before applying their within-group dependencies.
func (f *LU) forwardColumn(out []float64, stride int) int {
	i, n := 0, f.n
	for ; i+4 <= n; i += 4 {
		x := out[i*stride:]
		a, b, c, d := x[0], x[stride], x[2*stride], x[3*stride]
		p, q, r, s := f.lu[i*n:][:n], f.lu[(i+1)*n:][:n], f.lu[(i+2)*n:][:n], f.lu[(i+3)*n:][:n]
		for j := range i {
			v := out[j*stride]
			a -= p[j] * v
			b -= q[j] * v
			c -= r[j] * v
			d -= s[j] * v
		}
		b -= q[i] * a
		c -= r[i] * a
		d -= s[i] * a
		c -= r[i+1] * b
		d -= s[i+1] * b
		d -= s[i+2] * c
		x[0], x[stride], x[2*stride], x[3*stride] = a, b, c, d
	}
	return i
}
