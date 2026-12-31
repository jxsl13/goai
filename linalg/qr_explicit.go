package linalg

import (
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// FactorQRExplicit builds a reusable least-squares factor with an explicit
// reduced Q. It retains m×n+n×n float64 values and does not retain a.
// Forming Q costs more up front than [FactorQR], but each [QRFactor.Solve]
// can then project the right-hand side with one matrix multiplication.
// This changes rounding compared with applying Householder reflectors
// directly. Both constructors reject a zero diagonal entry of R.
func FactorQRExplicit(a *tensor.Tensor) (*QRFactor, error) {
	q, r, err := QR(a)
	if err != nil {
		return nil, err
	}
	f := qrFactor{m: q.Shape()[0], n: q.Shape()[1], r: r.Storage().F64()}
	if err := f.checkRank(); err != nil {
		return nil, err
	}
	return &QRFactor{factor: f, q: q.Storage().F64()}, nil
}

func (f *QRFactor) solveExplicit(b *tensor.Tensor) *tensor.Tensor {
	m, n := f.factor.m, f.factor.n
	cols := 1
	shape := tensor.Shape{n}
	if b.Ndim() == 2 {
		cols = b.Shape()[1]
		shape = tensor.Shape{n, cols}
	}
	result := tensor.New(tensor.F64, shape)
	if cols == 0 {
		return result
	}
	dst := result.Storage().F64()
	var rhs []float64
	if b.Dtype() == tensor.F64 && b.Strides()[0] == cols && (cols == 1 || b.Strides()[1] == 1) {
		rhs = b.Storage().F64()[b.Offset():][:m*cols]
	} else {
		rhs = make([]float64, m*cols)
		copyCholRHS(rhs, b, m, cols)
	}
	if cols == 1 {
		// Accumulate -Qᵀb with the same ordered row kernel used in substitution.
		subtractRows(dst, f.q, rhs, n, 1, m)
		for i := n - 1; i >= 0; i-- {
			row := f.factor.r[i*n:][:n]
			dst[i] = (-dst[i] - dot4(row[i+1:], dst[i+1:], n-i-1)) / row[i]
		}
		return result
	}
	if cols >= 48 && m*n*cols >= 1<<17 {
		parallel.Rows((cols+15)/16, func(lo, hi int) {
			first := 16 * lo
			width := min(16*hi, cols) - first
			f.project(dst[first:], rhs[first:], cols, width, 0, n)
			f.factor.substitute(dst[first:], cols, width)
		})
		return result
	}
	groups := max(1, n/4)
	project := func(lo, hi int) {
		end := 4 * hi
		if hi == groups {
			end = n
		}
		f.project(dst, rhs, cols, cols, 4*lo, end)
	}
	if m*n*cols >= 1<<17 {
		parallel.Rows(groups, project)
	} else {
		project(0, groups)
	}
	f.factor.substitute(dst, cols, cols)
	return result
}

// Each worker owns a rectangular slice of QᵀB.
func (f *QRFactor) project(dst, rhs []float64, cols, width, first, end int) {
	m, n := f.factor.m, f.factor.n
	i := first
	for ; i+4 <= end; i += 4 {
		j := projectFour(dst[i*cols:], f.q[i:], rhs, m, n, cols, width)
		if j < width {
			for r := i; r < i+4; r++ {
				f.projectRow(dst[r*cols+j:][:width-j], rhs[j:], cols, r)
			}
		}
	}
	// A final partial group shares its worker with a complete one.
	// Overwrite a few already projected rows to keep the vector path.
	tail := 0
	if i < end && i > first {
		tail = projectFour(dst[(end-4)*cols:], f.q[end-4:], rhs, m, n, cols, width)
	}
	for ; i < end && tail < width; i++ {
		f.projectRow(dst[i*cols+tail:][:width-tail], rhs[tail:], cols, i)
	}
}

func (f *QRFactor) projectRow(dst, rhs []float64, cols, i int) {
	subtractRows(dst, rhs, f.q[i:], cols, f.factor.n, f.factor.m)
	for j := range dst {
		dst[j] = -dst[j]
	}
}

// Each row consumes solved rows in ascending order, independently
// for every right-hand side in the panel.
func (f qrFactor) substitute(dst []float64, cols, width int) {
	n := f.n
	for i := n - 1; i >= 0; i-- {
		row := dst[i*cols:][:width]
		if i+1 < n {
			subtractRows(row, dst[(i+1)*cols:], f.r[i*n+i+1:], cols, 1, n-i-1)
		}
		for j := range row {
			row[j] /= f.r[i*n+i]
		}
	}
}
