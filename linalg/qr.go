package linalg

import (
	"fmt"
	"math"
	"runtime"

	internal "github.com/jxsl13/goai/internal/linalg"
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
	q = tensor.New(tensor.F64, tensor.Shape{m, n})
	dst := q.Storage().F64()
	// With one unpadded panel the result has exactly the working layout.
	// R and all reflector vectors are independent before Q overwrites it.
	var scratch []float64
	if n <= qrWidth && internal.QRPitch(n) == n {
		scratch = dst
	}
	f := factorQRWithScratch(a, m, n, r.Storage().F64(), scratch)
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
		if scratch == nil {
			p.store(dst, n, m)
		}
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
	if err := f.checkRank(); err != nil {
		return nil, err
	}
	return f.solve(b), nil
}

func (f qrFactor) checkRank() error {
	n := f.n
	for k := range n {
		if f.r[k*n+k] == 0 {
			return fmt.Errorf("linalg: Lstsq of a rank-deficient matrix (zero R[%d,%d])", k, k)
		}
	}
	return nil
}

// QRFactor owns a compact set of Householder reflectors and an upper
// triangular factor for repeated least-squares solves. See [FactorQR].
type QRFactor struct{ factor qrFactor }

// FactorQR factors a tall or square matrix for repeated calls to
// [QRFactor.Solve]. It does not retain a. Like [Lstsq], it rejects
// a zero diagonal entry of R and does not estimate numerical rank.
func FactorQR(a *tensor.Tensor) (*QRFactor, error) {
	m, n, err := shapeMN(a)
	if err != nil {
		return nil, err
	}
	if m < n {
		return nil, fmt.Errorf("linalg: FactorQR needs m ≥ n, got %dx%d", m, n)
	}
	f := factorQR(a, m, n, make([]float64, n*n))
	if err := f.checkRank(); err != nil {
		return nil, err
	}
	// A retained factor is immutable. Each solve gets its own workspace.
	f.scratch = nil
	return &QRFactor{factor: f}, nil
}

// Solve returns a fresh float64 least-squares solution for a vector [m]
// or matrix [m,k]. The result has shape [n] or [n,k] respectively.
// It leaves b unchanged and can run concurrently on the same factor.
func (f *QRFactor) Solve(b *tensor.Tensor) (*tensor.Tensor, error) {
	if f == nil || f.factor.n == 0 {
		return nil, fmt.Errorf("linalg: uninitialized QR factor")
	}
	m := f.factor.m
	if b.Ndim() < 1 || b.Ndim() > 2 || b.Shape()[0] != m {
		return nil, fmt.Errorf("linalg: QRFactor.Solve rhs must be [%d] or [%d,k], got %v", m, m, b.Shape())
	}
	return f.factor.solve(b), nil
}

func (f qrFactor) solve(b *tensor.Tensor) *tensor.Tensor {
	m, n := f.m, f.n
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
			if i+1 < n {
				subtractRows(row, p.data[(i+1)*p.pitch:], f.r[i*n+i+1:], p.pitch, 1, n-i-1)
			}
			for c := range row {
				row[c] /= f.r[i*n+i]
			}
		}
		p.store(dst, cols, n)
	})
	return result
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
	return factorQRWithScratch(a, m, n, r, nil)
}

func factorQRWithScratch(a *tensor.Tensor, m, n int, r, scratch []float64) qrFactor {
	count := (n + qrWidth - 1) / qrWidth
	parts := 1
	if count >= 3 && m*n*n >= 1<<21 {
		parts = min(4, count-1, runtime.GOMAXPROCS(0), parallel.Workers())
	}
	size := m * internal.QRPitch(min(qrWidth, n))
	if scratch == nil {
		scratch = make([]float64, parts*size)
	}
	f := qrFactor{m: m, n: n, r: r, finite: true, h: make([]qrReflector, n), scratch: scratch}
	vectors := make([]float64, m*n-n*(n-1)/2)
	if parts == 1 {
		for first := 0; first < n; first += qrWidth {
			width := min(qrWidth, n-first)
			p := qrPanel{data: scratch, first: first, width: width, pitch: internal.QRPitch(width)}
			p.load(a, m)
			p.apply(f.h, 0, first)
			f.factorPanel(p, vectors)
		}
		return f
	}
	f.finite = f.factorBatches(a, vectors, size, parts)
	return f
}

func (f qrFactor) factorBatches(a *tensor.Tensor, vectors []float64, size, parts int) bool {
	m, n, scratch := f.m, f.n, f.scratch
	p := qrPanel{data: scratch[:size], first: 0, width: qrWidth, pitch: qrWidth}
	p.load(a, m)
	f.factorPanel(p, vectors)
	// Each batch applies all reflectors from previous batches in
	// parallel. Columns within the batch then see the new reflectors
	// in increasing order. Only the leading panel creates reflectors
	// during the parallel pass.
	panels := make([]qrPanel, parts)
	var base int
	load := func(lo, hi int) {
		for t := lo; t < hi; t++ {
			first := base + t*qrWidth
			width := min(qrWidth, n-first)
			p := qrPanel{data: scratch[t*size:][:size], first: first, width: width, pitch: internal.QRPitch(width)}
			p.load(a, m)
			p.apply(f.h, 0, base)
			if t == 0 {
				f.factorPanel(p, vectors)
			}
			panels[t] = p
		}
	}
	for base = qrWidth; base < n; {
		length := min(parts, (n-base+qrWidth-1)/qrWidth)
		// Avoid a final batch with only one full panel.
		if length == parts && n-base == (parts+1)*qrWidth && parts > 2 {
			length--
		}
		parallel.Rows(length, load)
		for _, p := range panels[1:length] {
			p.apply(f.h, base, p.first)
			f.factorPanel(p, vectors)
		}
		base += length * qrWidth
	}
	return f.finite
}

func (p qrPanel) apply(h []qrReflector, start, end int) {
	for k := start; k < end; k++ {
		if h[k].active {
			p.reflect(k, h[k].v, h[k].beta)
		}
	}
}

func (f *qrFactor) factorPanel(p qrPanel, vectors []float64) {
	m, n, r := f.m, f.n, f.r
	// Preceding columns store m, m-1, ... entries. Each panel owns
	// a disjoint segment of the reflector buffer.
	vectors = vectors[p.first*m-p.first*(p.first-1)/2:]
	for j := range p.width {
		k := p.first + j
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
		var applied bool
		if j+1 < p.width {
			vtv, applied = internal.BuildPanel(p.data[k*p.pitch:], v, p.pitch, j)
		}
		if !applied {
			for _, x := range v {
				vtv += x * x
			}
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
		if j+1 < p.width && !applied {
			p.reflect(k, v, beta)
		}
	}
}

// Reuse disjoint panels of factorization scratch where available.
// A retained factor has no shared mutable storage.
func (f qrFactor) panels(cols int, body func(qrPanel)) {
	count := (cols + qrWidth - 1) / qrWidth
	if count == 0 {
		return
	}
	run := func(lo, hi int) {
		work := f.scratch
		size := f.m * internal.QRPitch(min(qrWidth, cols))
		if (lo+1)*size <= len(work) {
			work = work[lo*size:][:size]
		} else {
			work = make([]float64, size)
		}
		for p := lo; p < hi; p++ {
			first := p * qrWidth
			width := min(qrWidth, cols-first)
			body(qrPanel{data: work, first: first, width: width, pitch: internal.QRPitch(width)})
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
		if sy == width && p.pitch == width && (sx == 1 || width == 1) {
			copy(dst[:m*width], data[off:][:m*width])
		} else if sx == 1 {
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
	if p.width == stride && p.pitch == stride {
		copy(dst[:m*stride], p.data[:m*stride])
		return
	}
	for i := range m {
		copy(dst[i*stride+p.first:][:p.width], p.data[i*p.pitch:][:p.width])
	}
}

// Apply H = I - beta*v*vᵀ. Each dot product uses the original row order.
func (p qrPanel) reflect(k int, v []float64, beta float64) {
	internal.ReflectPanel(p.data[k*p.pitch:], v, beta, p.pitch)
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
