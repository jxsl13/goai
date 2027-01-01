package classic

import (
	"math"
	"math/bits"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

const olsGramLimit = 256

// A row [x,1,y] contributes its lower outer product to both XᵀX
// and Xᵀy. The final row holds the RHS. The solve reads only the lower
// triangle, so the upper triangle never has to be formed.
func (m *LinearRegression) fitGram(x [][]float64, y []float64, d int, sparse bool, columns []uint64) error {
	size := d + 2
	stride := (size + 3) &^ 3
	data := make([]float64, size*stride)
	if columns != nil {
		binaryOLS(columns, y, d, stride, data)
	} else if !sparse || !sparseOLS(x, y, d, stride, data) {
		olsGram(x, y, d, stride, data)
	}
	return m.solveOLSGram(data, stride, d)
}

func (m *LinearRegression) solveOLSGram(data []float64, stride, d int) error {
	gram := make([][]float64, d+1)
	for i := range gram {
		gram[i] = data[i*stride:][: d+1 : d+1]
	}
	rhs := data[(d+1)*stride:][:d+1]
	beta := make([]float64, d+1)
	if err := solveGram(gram, rhs, beta, stride); err != nil {
		return err
	}
	m.Coef, m.Intercept = beta[:d], beta[d]
	return nil
}

// Workers own disjoint rows of the triangle and process samples in
// ascending order. Only the contributing prefix of each row is packed.
func olsGram(x [][]float64, y []float64, d, stride int, data []float64) {
	n, size := len(x), d+2
	band := func(first, last int) {
		var block [4][olsGramLimit + 4]float64
		width := min(d, last)
		r := 0
		// SIMD loads up to the next four-feature boundary. Read input
		// rows directly when that entire prefix is within the features.
		if (last+3)&^3 <= d {
			for ; r+4 <= n; r += 4 {
				accumulateGram4(data, stride, x[r], x[r+1], x[r+2], x[r+3], first, last)
			}
		}
		for ; r+4 <= n; r += 4 {
			for i := range block {
				copy(block[i][:width], x[r+i])
				block[i][d], block[i][d+1] = 1, y[r+i]
			}
			accumulateGram4(data, stride, block[0][:], block[1][:], block[2][:], block[3][:], first, last)
		}
		for ; r < n; r++ {
			row := block[0][:]
			copy(row[:width], x[r])
			row[d], row[d+1] = 1, y[r]
			for i := first; i < last; i++ {
				dst := data[i*stride:][:i+1]
				for j := range dst {
					dst[j] += row[i] * row[j]
				}
			}
		}
	}
	workers := min(size, parallel.Workers(), runtime.GOMAXPROCS(0))
	if workers == 1 || n*size*size < 1<<18 {
		band(0, size)
		return
	}
	cuts := triangularBands(size, workers)
	parallel.Rows(len(cuts)-1, func(lo, hi int) { band(size-cuts[hi], size-cuts[lo]) })
}

// Sample the density before building an index of the nonzeros in each
// row. Revert to full arithmetic for non-finite inputs, where multiplying
// by zero can produce NaN.
func olsLowDensity(x [][]float64, d int) bool {
	if d < 16 {
		return false
	}
	samples := min(len(x), 32)
	count := 0
	for i := range samples {
		for _, v := range x[i*len(x)/samples] {
			if v != 0 {
				count++
			}
		}
	}
	return count*4 <= samples*d
}

func sparseOLS(x [][]float64, y []float64, d, stride int, data []float64) bool {
	if len(x)*d >= 1<<18 && runtime.GOMAXPROCS(0) > 1 {
		return parallelSparseOLS(x, y, d, stride, data)
	}
	var indices [olsGramLimit]int
	intercept, rhs := data[d*stride:], data[(d+1)*stride:]
	for r, row := range x {
		target := y[r]
		if !(math.Abs(target) < math.Inf(1)) {
			clear(data)
			return false
		}
		used := 0
		for i, v := range row {
			if v == 0 {
				continue
			}
			if !(math.Abs(v) < math.Inf(1)) {
				clear(data)
				return false
			}
			indices[used] = i
			used++
			dst := data[i*stride:][:d]
			for _, j := range indices[:used] {
				dst[j] += v * row[j]
			}
			intercept[i] += v
			rhs[i] += v * target
		}
		rhs[d] += target
	}
	intercept[d] = float64(len(x))
	return true
}

// Build row masks independently, then split the output by feature.
// Every worker walks samples in order, even for sparse columns.
func parallelSparseOLS(x [][]float64, y []float64, d, stride int, data []float64) bool {
	type mask [olsGramLimit / 64]uint64
	rows := make([]mask, len(x))
	valid := make([]bool, len(x))
	parallel.Rows(len(x), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			if !(math.Abs(y[i]) < math.Inf(1)) {
				return
			}
			for j, v := range x[i] {
				if v != 0 {
					if !(math.Abs(v) < math.Inf(1)) {
						return
					}
					rows[i][j/64] |= 1 << uint(j%64)
				}
			}
			valid[i] = true
		}
	})
	for _, v := range valid {
		if !v {
			return false
		}
	}
	intercept, rhs := data[d*stride:], data[(d+1)*stride:]
	parallel.Rows(d, func(lo, hi int) {
		for r := range rows {
			row := x[r]
			for w := lo / 64; w <= (hi-1)/64; w++ {
				active := rows[r][w]
				if w == lo/64 {
					active &^= (uint64(1) << uint(lo%64)) - 1
				}
				if w == hi/64 {
					active &= (uint64(1) << uint(hi%64)) - 1
				}
				for ; active != 0; active &= active - 1 {
					i := w*64 + bits.TrailingZeros64(active)
					v := row[i]
					dst := data[i*stride:][:d]
					for g := 0; g <= w; g++ {
						for m := rows[r][g]; m != 0; m &= m - 1 {
							j := g*64 + bits.TrailingZeros64(m)
							if j > i {
								break
							}
							dst[j] += v * row[j]
						}
					}
					intercept[i] += v
					rhs[i] += v * y[r]
				}
			}
		}
	})
	intercept[d] = float64(len(x))
	for _, target := range y {
		rhs[d] += target
	}
	return true
}

// Accumulate independent observations together. Each starts at the
// intercept and visits coefficients in the original order.
func (m *LinearRegression) predictRows(out []float64, x [][]float64) {
	if len(x) >= 64 && len(x)*len(m.Coef) >= 1<<16 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(x), func(lo, hi int) { m.predictBand(out[lo:hi], x[lo:hi]) })
		return
	}
	m.predictBand(out, x)
}

func (m *LinearRegression) predictBand(out []float64, x [][]float64) {
	i := olsPrefix(out, x, m.Coef, m.Intercept)
	for ; i+4 <= len(x); i += 4 {
		a, b, c, d := x[i], x[i+1], x[i+2], x[i+3]
		s0, s1, s2, s3 := m.Intercept, m.Intercept, m.Intercept, m.Intercept
		for j, w := range m.Coef {
			s0 += w * a[j]
			s1 += w * b[j]
			s2 += w * c[j]
			s3 += w * d[j]
		}
		out[i], out[i+1], out[i+2], out[i+3] = s0, s1, s2, s3
	}
	for ; i < len(x); i++ {
		sum := m.Intercept
		for j, v := range x[i] {
			sum += m.Coef[j] * v
		}
		out[i] = sum
	}
}
