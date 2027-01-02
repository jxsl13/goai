package linalg

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/tensor"
)

// CholeskyFactor holds a private lower triangular factor for repeated
// solves. Its Solve method may be called concurrently.
type CholeskyFactor struct {
	l       *tensor.Tensor
	n, band int
	mirror  *sync.Once
}

// FactorCholesky factors a symmetric positive-definite matrix once.
// It uses the same symmetry checks as Cholesky and compact storage
// for narrow bands. The factor does not retain a.
func FactorCholesky(a *tensor.Tensor) (*CholeskyFactor, error) {
	n, err := squareN(a)
	if err != nil {
		return nil, err
	}
	l, band, err := cholFactor(a, n, true, false)
	if err != nil {
		return nil, err
	}
	return newCholFactor(l, n, band), nil
}

// FactorCholeskyBanded factors a symmetric positive-definite matrix
// supplied in lower band storage, as in scipy.linalg.cholesky_banded
// with lower=True. For half-bandwidth w, ab has shape [w+1,n] with
// ab[d,j] = A[j+d,j]. The first row holds the diagonal. Entries where
// j+d >= n are ignored. The upper triangle is implicit. The factor
// occupies O(n*(w+1)) space and does not retain ab.
func FactorCholeskyBanded(ab *tensor.Tensor) (*CholeskyFactor, error) {
	rows, n, err := shapeMN(ab)
	if err != nil {
		return nil, err
	}
	if rows > n {
		return nil, fmt.Errorf("linalg: band matrix must have at most %d rows, got %d", n, rows)
	}
	band := rows - 1
	l := tensor.New(tensor.F64, tensor.Shape{n, cholPitch(n, band)})
	data, step := cholLayout(l, n)
	st := ab.Strides()
	var src []float64
	if ab.Dtype() == tensor.F64 {
		src = ab.Storage().F64()[ab.Offset():]
	}
	for i := range n {
		for j := max(0, i-band); j <= i; j++ {
			var v float64
			if src != nil {
				v = src[(i-j)*st[0]+j*st[1]]
			} else {
				v = ab.AtF64(i-j, j)
			}
			if !(math.Abs(v) < math.Inf(1)) {
				return nil, fmt.Errorf("linalg: nonfinite band entry at [%d,%d]", i-j, j)
			}
			data[i*step+j] = v
		}
	}
	if _, _, err := finishCholesky(l, n, band); err != nil {
		return nil, err
	}
	return newCholFactor(l, n, band), nil
}

func newCholFactor(l *tensor.Tensor, n, band int) *CholeskyFactor {
	f := &CholeskyFactor{l: l, n: n, band: band}
	if band == n-1 && n >= 768 {
		// Copies of a factor share both its storage and the initialization guard.
		f.mirror = new(sync.Once)
	}
	return f
}

// Solve returns a fresh float64 solution of A X = b using the stored
// factor. b must have shape [n] or [n,k] and is not modified.
func (f *CholeskyFactor) Solve(b *tensor.Tensor) (*tensor.Tensor, error) {
	if f.l == nil {
		return nil, fmt.Errorf("linalg: uninitialized Cholesky factor")
	}
	if b.Ndim() < 1 || b.Ndim() > 2 || b.Shape()[0] != f.n {
		return nil, fmt.Errorf("linalg: CholeskyFactor.Solve rhs must be [%d] or [%d,k], got %v", f.n, f.n, b.Shape())
	}
	// Only wide solves need a second layout. Narrow solves can run
	// concurrently since they touch only the lower triangle.
	mirrored := f.mirror != nil && b.Ndim() == 2 && b.Shape()[1] >= 24
	if mirrored {
		f.mirror.Do(func() { cholTranspose(f.l.Storage().F64(), f.n) })
	}
	return solveCholFactor(f.l, b, f.n, f.band, mirrored), nil
}

// A zero weight times an infinite value produces NaN. Track the first
// nonfinite value in each direction so omitted zero products have the
// same effect as dense substitution without expanding the factor.
func cholReplay(out, l []float64, n, cols, step, band int) {
	for j := range cols {
		bad := n
		for i := range n {
			v := out[i*cols+j]
			start := max(0, i-band)
			if bad < start {
				v = math.NaN()
			} else {
				for k := start; k < i; k++ {
					v -= l[i*step+k] * out[k*cols+j]
				}
				v /= l[i*step+i]
			}
			if !(math.Abs(v) < math.Inf(1)) {
				bad = min(bad, i)
			}
			out[i*cols+j] = v
		}
		bad = -1
		for i := n - 1; i >= 0; i-- {
			v := out[i*cols+j]
			end := min(n, i+band+1)
			if bad >= end {
				v = math.NaN()
			} else {
				for k := i + 1; k < end; k++ {
					v -= l[k*step+i] * out[k*cols+j]
				}
				v /= l[i*step+i]
			}
			if !(math.Abs(v) < math.Inf(1)) {
				bad = max(bad, i)
			}
			out[i*cols+j] = v
		}
	}
}
