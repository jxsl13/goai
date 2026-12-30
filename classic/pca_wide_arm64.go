//go:build !purego

package classic

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/internal/parallel"
)

// Short, wide inputs need just one triangle of the sample Gram matrix.
// Center into temporary storage that can also hold the QR fallback.
func (p *PCA) tryShortWide(be backend.Backend, x [][]float64, n, d, k int) (bool, error) {
	// Large serial products favor the backend's packed matrix multiply.
	if k < n && runtime.GOMAXPROCS(0) == 1 && n*n*d > 1<<21 {
		return false, nil
	}
	var err error
	withPCAPanel(d, (n+3)&^3, func(data []float64) {
		for i, row := range x {
			dst := data[i*d:][:d]
			for j, v := range row {
				dst[j] = v - p.Mean[j]
			}
		}
		if k < n {
			vals, u := pcaSampleGram(data, n, d, k)
			if strongPCA(vals, n, k) {
				p.Components = pcaProject(data, u, n, d, k)
				p.ExplainedVariance = vals[:k:k]
				return
			}
		}
		err = p.fitWideQR(backend.NewContext().WithBackend(be), data, n, d, k)
	})
	return true, err
}

func pcaSampleGram(data []float64, n, d, k int) ([]float64, [][]float64) {
	stride := (n + 3) &^ 3
	matrix := make([]float64, stride*stride)
	rows := make([][]float64, n)
	for i := range rows {
		rows[i] = matrix[i*stride:][:n:n]
	}
	// Number the 4x4 blocks of the lower triangle in row-major order.
	// Each worker starts at an arbitrary block and owns its output cells.
	groups := stride / 4
	count := groups * (groups + 1) / 2
	work := func(lo, hi int) {
		i := 0
		for (i+1)*(i+2)/2 <= lo {
			i++
		}
		j := lo - i*(i+1)/2
		for tile := lo; tile < hi; tile++ {
			pcaGramTile(matrix[4*(i*stride+j):], data[4*i*d:], data[4*j*d:], d, stride)
			j++
			if j > i {
				i++
				j = 0
			}
		}
	}
	if n*n*d >= 1<<18 {
		parallel.Rows(count, work)
	} else {
		work(0, count)
	}
	for i, row := range rows {
		for j := 0; j <= i; j++ {
			row[j] /= float64(n - 1)
			rows[j][i] = row[j]
		}
	}
	return linalg.SymEigTop(rows, k)
}

func pcaProject(data []float64, u [][]float64, n, d, k int) [][]float64 {
	rows := make([][]float64, k)
	out := make([]float64, k*d)
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := out[i*d : (i+1)*d : (i+1)*d]
			first := pcaProjectPrefix(row, data, u[i], n, d)
			for j, weight := range u[i] {
				for col, v := range data[j*d+first : (j+1)*d] {
					row[first+col] += weight * v
				}
			}
			var norm float64
			for _, v := range row {
				norm += v * v
			}
			scale := 1 / math.Sqrt(norm)
			for j := range row {
				row[j] *= scale
			}
			rows[i] = row
		}
	}
	if n*k*d >= 1<<16 {
		parallel.Rows(k, work)
	} else {
		work(0, k)
	}
	return rows
}

//go:noescape
func pcaProject8(dst, data, weights *float64, n, d, groups int)

func pcaProjectPrefix(row, data, weights []float64, n, d int) int {
	if d < 8 {
		return 0
	}
	pcaProject8(&row[0], &data[0], &weights[0], n, d, d/8)
	return d &^ 7
}

//go:noescape
func pcaGram4(dst, a, b *float64, d, stride int)

func pcaGramTile(dst, a, b []float64, d, stride int) {
	pcaGram4(&dst[0], &a[0], &b[0], d, stride)
	if d%2 != 0 {
		for i := range 4 {
			for j := range 4 {
				dst[i*stride+j] += a[(i+1)*d-1] * b[(j+1)*d-1]
			}
		}
	}
}
