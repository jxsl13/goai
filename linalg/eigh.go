package linalg

import (
	"fmt"
	"math"

	intlinalg "github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/tensor"
)

// Eigh computes the eigendecomposition of a real SYMMETRIC matrix, A = V·diag(w)·Vᵀ
// (numpy.linalg.eigh / LAPACK dsyev, §R119): w holds the real eigenvalues in ASCENDING order
// (w₀ ≤ w₁ ≤ … ≤ wₙ₋₁) and the COLUMNS of V are the corresponding orthonormal eigenvectors, so
// A·V[:,k] = w[k]·V[:,k] and VᵀV = I. It uses Householder tridiagonalization followed by the
// implicit-shift symmetric QL algorithm (the LAPACK dsyev family), backward stable for symmetric
// input with a bounded iteration count. a must be square and symmetric (checked to a relative
// tolerance). Returns fresh f64
// tensors: w of shape [n] and V of shape [n,n]; the input is not mutated.
func Eigh(a *tensor.Tensor) (w, v *tensor.Tensor, err error) {
	n, err := squareN(a)
	if err != nil {
		return nil, nil, err
	}
	// The solver returns its eigenvectors separately, so the input
	// workspace can become the final row-major output.
	v = tensor.New(tensor.F64, tensor.Shape{n, n})
	ma := v.Storage().F64()
	if a.Dtype() == tensor.F64 && a.IsContiguous() {
		copy(ma, a.Storage().F64()[a.Offset():])
	} else {
		for i := range n {
			for j := range n {
				ma[i*n+j] = a.AtF64(i, j)
			}
		}
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			//perfscan:ignore PS3016 symmetry-validation loop once/call, tiny vs O(n^3) SymEig
			if math.Abs(ma[i*n+j]-ma[j*n+i]) > 1e-9*(math.Abs(ma[i*n+j])+math.Abs(ma[j*n+i]))+1e-12 {
				return nil, nil, fmt.Errorf("linalg: Eigh needs a symmetric matrix; A[%d,%d]=%g != A[%d,%d]=%g",
					i, j, ma[i*n+j], j, i, ma[j*n+i])
			}
		}
	}
	vals, vecs := intlinalg.SymEigInPlace(ma, n) // eigenvalues DESCENDING; vecs[k] = k-th eigenvector
	w = tensor.New(tensor.F64, tensor.Shape{n})
	wOut, vOut := w.Storage().F64(), v.Storage().F64()
	for k := range n {
		wOut[k] = vals[n-1-k]
	}
	for start := 0; start < n; start += 32 {
		for k := range n {
			col := vecs[n-1-k]
			for r := start; r < min(n, start+32); r++ {
				vOut[r*n+k] = col[r]
			}
		}
	}
	return w, v, nil
}
