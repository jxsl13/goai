package linalg

import (
	"math"

	internal "github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// A fully populated row connects all columns, so the disjoint and
// independent-group shortcuts cannot apply.
func denseFirstRow(a *tensor.Tensor, n int) bool {
	for j := range n {
		if a.AtF64(0, j) == 0 {
			return false
		}
	}
	return true
}

type svdReduction struct {
	top    qrFactor
	leaves []qrFactor
	stack  []float64
}

// Factor fixed row blocks independently, then factor the stack of their
// triangular factors. Only the scheduling depends on the worker count.
func reduceRows(a *tensor.Tensor, m, n int, r []float64) (svdReduction, bool) {
	parts := min(8, m/max(256, 8*n))
	if parts < 2 {
		top := factorQR(a, m, n, r)
		return svdReduction{top: top}, top.finite
	}
	stack := tensor.New(tensor.F64, tensor.Shape{parts * n, n})
	f := svdReduction{leaves: make([]qrFactor, parts), stack: stack.Storage().F64()}
	parallel.Rows(parts, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			start, end := i*m/parts, (i+1)*m/parts
			rows, err := a.Slice(0, start, end)
			if err != nil {
				continue
			}
			f.leaves[i] = factorQR(rows, end-start, n, f.stack[i*n*n:][:n*n])
		}
	})
	for _, block := range f.leaves {
		if !block.finite {
			return svdReduction{}, false
		}
	}
	f.top = factorQR(stack, parts*n, n, r)
	return f, f.top.finite
}

// A = Q R and Q has orthonormal columns. Decomposing R preserves
// the singular values and the right vectors. Keep Q implicit until a
// caller needs the left factor. Square inputs bypass this reduction.
func reducedSVD(a *tensor.Tensor, m, n int, wide, vectors bool) (svdFactors, bool) {
	r := make([]float64, n*n)
	if m == n {
		qrPanel{data: r, pitch: n, width: n}.load(a, m)
		return solveReduced(r, m, n, wide, vectors, nil)
	}
	qr, ok := reduceRows(a, m, n, r)
	if !ok {
		return svdFactors{}, false
	}
	var largest float64
	smallest := math.Inf(1)
	for i, h := range qr.top.h {
		diag := math.Abs(r[i*n+i])
		if !h.active || !(diag >= 0x1p-200 && diag <= 0x1p200) {
			return svdFactors{}, false
		}
		smallest = min(smallest, diag)
		largest = max(largest, diag)
	}
	// Reject visibly dependent columns before doing any sweeps. The
	// diagonal alone cannot detect every ill-conditioned matrix, so
	// check the singular values themselves before accepting the result.
	if smallest < largest*svdRelativeFloor {
		return svdFactors{}, false
	}
	return solveReduced(r, m, n, wide, vectors, &qr)
}

// Below this ratio the normwise error of QR can affect small singular
// values disproportionately. Use direct Jacobi instead.
const svdRelativeFloor = 1e-4

func solveReduced(r []float64, m, n int, wide, vectors bool, qr *svdReduction) (svdFactors, bool) {
	var peak float64
	for _, v := range r {
		peak = max(peak, math.Abs(v))
	}
	// Keep squared norms and the products in the shift at ordinary scales.
	if !(peak >= 0x1p-200 && peak <= 0x1p200) {
		return svdFactors{}, false
	}
	col, vt, sigma, ok := bidiagonalSVD(r, n, vectors)
	if !ok {
		return svdFactors{}, false
	}
	largest, smallest := 0., math.Inf(1)
	for _, v := range sigma {
		largest = max(largest, v)
		smallest = min(smallest, v)
	}
	if !(largest >= 0x1p-200 && largest <= 0x1p200 && smallest >= largest*svdRelativeFloor) {
		return svdFactors{}, false
	}
	return svdFactors{m: m, n: n, wide: wide, col: col, vT: vt, sigma: sigma, order: singularOrder(sigma), qr: qr}, true
}

// Apply Q to an n-row panel padded with zeros below row n.
func (f qrFactor) expand(p qrPanel) {
	clear(p.data[f.n*p.pitch:])
	for k := f.n - 1; k >= 0; k-- {
		if f.h[k].active {
			p.reflect(k, f.h[k].v, f.h[k].beta)
		}
	}
}

// Multiply by the thin Q without constructing it. Reuse the stack of
// triangular factors for the top-level result and each leaf's panel
// workspace for the last expansion.
func (f svdFactors) expandProduct(out []float64, transpose bool, fill func(qrPanel)) {
	store := func(p qrPanel, start, rows int) {
		if !transpose {
			p.store(out[start*f.n:], f.n, rows)
			return
		}
		for j := range p.width {
			dest := out[(p.first+j)*f.m+start:][:rows]
			for i := range dest {
				dest[i] = p.data[i*p.pitch+j]
			}
		}
	}
	qr := f.qr
	qr.top.panels(f.n, func(p qrPanel) {
		fill(p)
		qr.top.expand(p)
		if len(qr.leaves) == 0 {
			store(p, 0, f.m)
		} else {
			p.store(qr.stack, f.n, qr.top.m)
		}
	})
	if len(qr.leaves) == 0 {
		return
	}
	parallel.Rows(len(qr.leaves), func(lo, hi int) {
		for part := lo; part < hi; part++ {
			block := qr.leaves[part]
			for first := 0; first < f.n; first += qrWidth {
				width := min(qrWidth, f.n-first)
				p := qrPanel{data: block.scratch, first: first, width: width, pitch: internal.QRPitch(width)}
				for i := range f.n {
					copy(p.data[i*p.pitch:][:width], qr.stack[(part*f.n+i)*f.n+first:][:width])
				}
				block.expand(p)
				store(p, part*f.m/len(qr.leaves), block.m)
			}
		}
	})
}

func (f svdFactors) expandLeft(out []float64) {
	f.expandProduct(out, false, func(p qrPanel) {
		for j := range p.width {
			idx := f.order[p.first+j]
			s := f.sigma[idx]
			for i, v := range f.col[idx] {
				p.data[i*p.pitch+j] = v / s
			}
		}
	})
}

// (A⁺)ᵀ = Q (R⁺)ᵀ. Form the small inverse product one panel at
// a time and write it in the orientation of the original input.
func (f svdFactors) expandInverse(out []float64, active []int, inv []float64) {
	f.expandProduct(out, !f.wide, func(p qrPanel) {
		clear(p.data[:f.n*p.pitch])
		for _, k := range active {
			for j := range p.width {
				scale := f.vT[k*f.n+p.first+j] * inv[k]
				for i, v := range f.col[k] {
					p.data[i*p.pitch+j] += scale * v
				}
			}
		}
	})
}
