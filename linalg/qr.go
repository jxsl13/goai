package linalg

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// QR computes the reduced (economy) QR decomposition of an m×n matrix a with m ≥ n via Householder
// reflections (§R116; Golub & Van Loan §5.1-5.2, LAPACK dgeqrf): A = Q·R with Q ∈ R^{m×n} having
// orthonormal columns (QᵀQ = I_n) and R ∈ R^{n×n} upper-triangular. Householder QR is backward-stable
// (unlike classical Gram-Schmidt). Returns fresh f64 tensors; the input is not mutated.
func QR(a *tensor.Tensor) (q, r *tensor.Tensor, err error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return nil, nil, err
	}
	if m < n {
		return nil, nil, fmt.Errorf("linalg: QR needs m ≥ n (tall/square), got %dx%d", m, n)
	}
	r = tensor.New(tensor.F64, tensor.Shape{n, n})
	f := factorQR(a, m, n, r.Storage().F64())
	q = tensor.New(tensor.F64, tensor.Shape{m, n})
	dst := q.Storage().F64()
	f.panels(n, func(p qrPanel) {
		clear(p.data)
		for j := range p.width {
			p.data[(p.first+j)*p.pitch+j] = 1
		}
		// Reflectors below this identity panel initially see only zeros.
		last := p.first + p.width
		if !f.finite {
			last = n
		}
		for k := last - 1; k >= 0; k-- {
			if f.h[k].beta != 0 {
				p.reflect(k, f.h[k].v, f.h[k].beta)
			}
		}
		p.store(dst, n, m)
	})
	return q, r, nil
}

// Lstsq solves the least-squares problem min‖A·x − b‖₂ for an m×n matrix a with m ≥ n (overdetermined
// or square) via Householder QR (§R116; LAPACK dgels): apply Qᵀ to b, then back-substitute
// R·x = (Qᵀb)[0:n]. More stable than the normal equations AᵀA·x = Aᵀb. b is a vector [m] or matrix
// [m,k]; x has shape [n] or [n,k]. Errors if R is rank-deficient (a zero on its diagonal).
func Lstsq(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return nil, err
	}
	if m < n {
		return nil, fmt.Errorf("linalg: Lstsq needs m ≥ n, got %dx%d", m, n)
	}
	if b.Ndim() < 1 || b.Ndim() > 2 || b.Shape()[0] != m {
		return nil, fmt.Errorf("linalg: Lstsq rhs must be [%d] or [%d,k], got %v", m, m, b.Shape())
	}
	f := factorQR(a, m, n, make([]float64, n*n))
	for k := range n {
		if f.r[k*n+k] == 0 {
			return nil, fmt.Errorf("linalg: Lstsq of a rank-deficient matrix (zero R[%d,%d])", k, k)
		}
	}
	cols := 1
	shape := tensor.Shape{n}
	if b.Ndim() == 2 {
		cols = b.Shape()[1]
		shape = tensor.Shape{n, cols}
	}
	result := tensor.New(tensor.F64, shape)
	dst := result.Storage().F64()
	f.panels(cols, func(p qrPanel) {
		p.load(b, m)
		for k := range n {
			p.reflect(k, f.h[k].v, f.h[k].beta)
		}
		// Each row consumes solved rows in ascending order, independently
		// for every right-hand side in the panel.
		for i := n - 1; i >= 0; i-- {
			row := p.data[i*p.pitch:][:p.width]
			for j := i + 1; j < n; j++ {
				x := f.r[i*n+j]
				solved := p.data[j*p.pitch:][:p.width]
				for c, v := range solved {
					row[c] -= x * v
				}
			}
			for c := range row {
				row[c] /= f.r[i*n+i]
			}
		}
		p.store(dst, cols, n)
	})
	return result, nil
}

const qrWidth = 16

type qrReflector struct {
	v      []float64
	beta   float64
	active bool // factorization applied this reflector, even if beta underflowed
}

type qrFactor struct {
	m, n    int
	r       []float64
	h       []qrReflector
	scratch []float64
	finite  bool
}

// Process a few adjacent columns at a time. Every column receives the
// preceding reflectors in order. Save its upper triangle before reusing
// the panel for the next columns.
func factorQR(a *tensor.Tensor, m, n int, r []float64) qrFactor {
	f := qrFactor{
		m: m, n: n, r: r, finite: true,
		h:       make([]qrReflector, n),
		scratch: make([]float64, m*qrPitch(min(qrWidth, n))),
	}
	vectors := make([]float64, m*n-n*(n-1)/2)
	for first := 0; first < n; first += qrWidth {
		width := min(qrWidth, n-first)
		p := qrPanel{data: f.scratch, first: first, width: width, pitch: qrPitch(width)}
		p.load(a, m)
		for k := range first {
			if f.h[k].active {
				p.reflect(k, f.h[k].v, f.h[k].beta)
			}
		}
		for j := range width {
			k := first + j
			for i := range k {
				r[i*n+k] = p.data[i*p.pitch+j]
			}
			v := vectors[: m-k : m-k]
			vectors = vectors[m-k:]
			f.h[k].v = v
			var norm float64
			for i := range v {
				x := p.data[(k+i)*p.pitch+j]
				v[i] = x
				norm += x * x
			}
			r[k*n+k] = v[0]
			if norm == 0 {
				clear(v)
				continue
			}
			alpha := -math.Sqrt(norm)
			if v[0] < 0 {
				alpha = -alpha
			}
			v[0] -= alpha
			var vtv float64
			for _, x := range v {
				vtv += x * x
			}
			if vtv == 0 {
				continue
			}
			beta := 2 / vtv
			if math.IsNaN(beta) || math.IsInf(beta, 0) || math.IsInf(vtv, 0) {
				f.finite = false
			}
			f.h[k].beta = beta
			f.h[k].active = true
			r[k*n+k] = alpha
			if j+1 < width {
				p.reflect(k, v, beta)
			}
		}
	}
	return f
}

// Share the factorization scratch with the first output panel. Each
// additional worker owns a separate panel and writes disjoint columns.
func (f qrFactor) panels(cols int, body func(qrPanel)) {
	count := (cols + qrWidth - 1) / qrWidth
	if count == 0 {
		return
	}
	run := func(lo, hi int) {
		work := f.scratch
		size := f.m * qrPitch(min(qrWidth, cols-lo*qrWidth))
		if lo != 0 || len(work) < size {
			work = make([]float64, size)
		}
		for p := lo; p < hi; p++ {
			first := p * qrWidth
			width := min(qrWidth, cols-first)
			body(qrPanel{data: work, first: first, width: width, pitch: qrPitch(width)})
		}
	}
	if count > 1 && f.m*f.n*cols >= 1<<17 {
		// For many right-hand sides, keep the total panel workspace
		// bounded by roughly the size of the input plus one panel.
		parts := min(count, max(1, (f.n+qrWidth-1)/qrWidth))
		parallel.Rows(parts, func(lo, hi int) { run(lo*count/parts, hi*count/parts) })
	} else {
		run(0, count)
	}
}

// A final partial panel may have unused lanes. Arithmetic on each
// column is independent, and only the logical width is stored.
type qrPanel struct {
	data                []float64
	first, width, pitch int
}

func (p qrPanel) load(a *tensor.Tensor, m int) {
	dst, first, width := p.data, p.first, p.width
	sy, sx := a.Strides()[0], 0
	if a.Ndim() == 2 {
		sx = a.Strides()[1]
	}
	off := a.Offset() + first*sx
	switch a.Dtype() {
	case tensor.F64:
		data := a.Storage().F64()
		if sx == 1 {
			for i := range m {
				copy(dst[i*p.pitch:][:width], data[off+i*sy:][:width])
			}
		} else {
			strided.GatherMatrix(dst, data, m, width, p.pitch, sy, sx, off)
		}
	case tensor.F32:
		strided.GatherMatrix(dst, a.Storage().F32(), m, width, p.pitch, sy, sx, off)
	default:
		for i := range m {
			if a.Ndim() == 1 {
				dst[i] = a.AtF64(i)
				continue
			}
			for j := range width {
				dst[i*p.pitch+j] = a.AtF64(i, first+j)
			}
		}
	}
}

func (p qrPanel) store(dst []float64, stride, m int) {
	for i := range m {
		copy(dst[i*stride+p.first:][:p.width], p.data[i*p.pitch:][:p.width])
	}
}

// Apply H = I - beta*v*vᵀ. Each dot product uses the original row order.
func (p qrPanel) reflect(k int, v []float64, beta float64) {
	panel, width := p.data[k*p.pitch:], p.pitch
	if width == 1 {
		var dot float64
		for i, x := range v {
			dot += x * panel[i]
		}
		dot *= beta
		for i, x := range v {
			panel[i] -= dot * x
		}
		return
	}
	if vectorReflect(panel, v, beta, width) {
		return
	}
	var tmp [qrWidth]float64
	sums := tmp[:width]
	for i, x := range v {
		row := panel[i*width:][:width]
		for j, y := range row {
			sums[j] += x * y
		}
	}
	for j := range sums {
		sums[j] *= beta
	}
	for i, x := range v {
		row := panel[i*width:][:width]
		for j, y := range sums {
			row[j] -= y * x
		}
	}
}

// shapeMN validates a rank-2 non-empty matrix and returns its dimensions.
func shapeMN(a *tensor.Tensor) (m, n int, err error) {
	if a.Ndim() != 2 {
		return 0, 0, fmt.Errorf("linalg: expected a rank-2 matrix, got %v", a.Shape())
	}
	m, n = a.Shape()[0], a.Shape()[1]
	if m == 0 || n == 0 {
		return 0, 0, fmt.Errorf("linalg: empty matrix %v", a.Shape())
	}
	return m, n, nil
}
