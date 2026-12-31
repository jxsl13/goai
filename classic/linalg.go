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
		row, out := a[i][:i+1], factor[i][:i+1]
		j := 0
		// Four off-diagonal entries share the same prefix of this row.
		// Finish the short triangular dependency between them in order.
		for ; j+4 <= i; j += 4 {
			f0, f1 := factor[j][:j+1], factor[j+1][:j+2]
			f2, f3 := factor[j+2][:j+3], factor[j+3][:j+4]
			s0, s1, s2, s3 := row[j], row[j+1], row[j+2], row[j+3]
			for k, v := range out[:j] {
				s0 -= v * f0[k]
				s1 -= v * f1[k]
				s2 -= v * f2[k]
				s3 -= v * f3[k]
			}
			v0 := s0 / f0[j]
			s1 -= v0 * f1[j]
			v1 := s1 / f1[j+1]
			s2 -= v0 * f2[j]
			s2 -= v1 * f2[j+1]
			v2 := s2 / f2[j+2]
			s3 -= v0 * f3[j]
			s3 -= v1 * f3[j+1]
			s3 -= v2 * f3[j+2]
			out[j], out[j+1], out[j+2], out[j+3] = v0, v1, v2, s3/f3[j+3]
		}
		for ; j <= i; j++ {
			v := row[j]
			f := factor[j][:j+1]
			for k, x := range out[:j] {
				v -= x * f[k]
			}
			if i != j {
				out[j] = v / f[j]
				continue
			}
			if v <= 0 {
				return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", v, i)
			}
			out[i] = math.Sqrt(v)
		}
	}
	return cholSubstitute(factor, b, x)
}

func cholSubstitute(factor [][]float64, b, x []float64) error {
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
