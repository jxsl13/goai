package classic

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/tensor"
)

// pcaGram diagonalizes XXᵀ/(samples-1) for rows, XᵀX/(samples-1)
// otherwise. The product belongs to this fit, so scale it in place.
func pcaGram(ctx *backend.Context, x *tensor.Tensor, rows bool, size, samples, k int) ([]float64, [][]float64, error) {
	xt, err := x.Transpose(0, 1)
	if err != nil {
		return nil, nil, err
	}
	a, b := xt, x
	if rows {
		a, b = b, a
	}
	product, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, nil)
	if err != nil {
		return nil, nil, err
	}
	data := product[0].Storage().F64()
	gram := make([][]float64, size)
	for i := range gram {
		row := data[i*size : (i+1)*size : (i+1)*size]
		for j := range row {
			row[j] /= float64(samples - 1)
		}
		gram[i] = row
	}
	values, vectors := linalg.SymEigTop(gram, k)
	return values, vectors, nil
}

// For n << d the sample Gram matrix has the same positive eigenvalues
// as feature covariance, with O(n²) storage and an O(n³) eigensolve.
// If u is a sample eigenvector then Xᵀu is its feature-space direction.
func (p *PCA) fitWide(ctx *backend.Context, x *tensor.Tensor, n, d, k int) error {
	if k < n {
		vals, u, err := pcaGram(ctx, x, true, n, n, k)
		if err != nil {
			return err
		}
		// Back-projection amplifies roundoff for small singular values. Use
		// an orthogonal reduction instead when a requested direction is weak.
		if strongPCA(vals, n, k) {
			left := tensor.New(tensor.F64, tensor.Shape{k, n})
			data := left.Storage().F64()
			for i := range k {
				copy(data[i*n:(i+1)*n], u[i])
			}
			projected, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{left, x}, nil)
			if err != nil {
				return err
			}
			data = projected[0].Storage().F64()
			p.Components = make([][]float64, k)
			for i := range k {
				row := data[i*d : (i+1)*d : (i+1)*d]
				var norm float64
				for _, v := range row {
					norm += v * v
				}
				scale := 1 / math.Sqrt(norm)
				for j := range row {
					row[j] *= scale
				}
				p.Components[i] = row
			}
			p.ExplainedVariance = vals[:k:k]
			return nil
		}
	}
	return p.fitWideQR(ctx, x.Storage().F64(), n, d, k)
}

// A zero singular value cannot be back-projected. Factor Xᵀ = QR,
// storing the Householder vectors in the private centered rows. The
// eigenvectors of RRᵀ, padded with zeros, and any extra coordinate
// vectors give an orthonormal basis after applying Q in reverse order.
func (p *PCA) fitWideQR(ctx *backend.Context, data []float64, n, d, k int) error {
	r := tensor.New(tensor.F64, tensor.Shape{n, n})
	upper := r.Storage().F64()
	beta := make([]float64, n)
	pcaQR(data, upper, beta, n, d)
	vals, u, err := pcaGram(ctx, r, true, n, n, min(n, k))
	if err != nil {
		return err
	}
	p.ExplainedVariance = make([]float64, k)
	for i, v := range vals {
		p.ExplainedVariance[i] = max(0, v)
	}
	p.Components = pcaQRComponents(data, beta, u, n, d, k)
	return nil
}

func strongPCA(vals []float64, n, k int) bool {
	return vals[k-1] > 1e-6*vals[0] && vals[k-1] > 1e-280 && vals[0] < math.MaxFloat64/float64(n)
}
