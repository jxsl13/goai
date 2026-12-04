// Package classic is layer L4: classical machine learning — OLS linear
// regression, softmax (multinomial logistic) regression, k-means (Lloyd), and
// PCA (Jacobi eigendecomposition). All f64; goldens come from real sklearn
// (§T25, §V1).
package classic

import (
	"fmt"
	"math"
)

// cholSolve solves A·x = b and leaves A and b available for damped Newton retries.
func cholSolve(a [][]float64, b []float64) ([]float64, error) {
	n := len(b)
	factor := make([][]float64, n)
	data := make([]float64, n*n)
	for i := range factor {
		factor[i] = data[i*n : (i+1)*n]
	}
	x := make([]float64, n)
	if err := cholSolveTo(a, b, factor, x); err != nil {
		return nil, err
	}
	return x, nil
}

// cholSolveTo factors the lower triangle of A and solves L·z = b then Lᵀ·x = z.
// The factor can alias A and x can alias b when the input may be overwritten.
func cholSolveTo(a [][]float64, b []float64, factor [][]float64, x []float64) error {
	for i := range b {
		for j := 0; j <= i; j++ {
			s := a[i][j]
			for k := range j {
				s -= factor[i][k] * factor[j][k]
			}
			if i != j {
				factor[i][j] = s / factor[j][j]
				continue
			}
			if s <= 0 {
				return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", s, i)
			}
			factor[i][i] = math.Sqrt(s)
		}
	}
	for i, v := range b {
		for j := range i {
			v -= factor[i][j] * x[j]
		}
		x[i] = v / factor[i][i]
	}
	for i := len(b) - 1; i >= 0; i-- {
		v := x[i]
		for j := i + 1; j < len(b); j++ {
			v -= factor[j][i] * x[j]
		}
		x[i] = v / factor[i][i]
	}
	return nil
}

// The symmetric eigendecomposition PCA uses now lives in internal/linalg.SymEig
// (shared with nn.GaLore).
