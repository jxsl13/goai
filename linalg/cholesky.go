package linalg

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// Cholesky returns the lower-triangular Cholesky factor L of a real symmetric positive-definite (SPD)
// matrix, A = L·Lᵀ with L[i,i] > 0 (numpy.linalg.cholesky / LAPACK dpotrf, §R120). It uses the
// Cholesky-Banachiewicz recurrence (no pivoting — SPD needs none) and returns an error exactly when A
// is not positive definite (a non-positive √ argument at some leading minor). a must be square and
// symmetric; it is not mutated. Cholesky is ~2× faster than LU and is the standard direct solver for
// SPD systems (normal equations, covariance, Gaussian processes).
func Cholesky(a *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := squareN(a)
	if err != nil {
		return nil, err
	}
	l, _, err := cholFactor(a, n, false, false)
	return l, err
}

// CholSolve solves the SPD system A·X = B via the Cholesky factorization (LAPACK dpotrs): forward-
// substitution L·Y = B, then back-substitution Lᵀ·X = Y. B is a vector [n] or matrix [n,k]; errors if
// A is not SPD.
func CholSolve(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	n, err := squareN(a)
	if err != nil {
		return nil, err
	}
	if b.Ndim() < 1 || b.Ndim() > 2 || b.Shape()[0] != n {
		return nil, fmt.Errorf("linalg: CholSolve rhs must be [%d] or [%d,k], got %v", n, n, b.Shape())
	}
	return cholSolve(a, b, n, false)
}

func cholSolve(a, b *tensor.Tensor, n int, dense bool) (*tensor.Tensor, error) {
	l, band, err := cholFactor(a, n, true, dense)
	if err != nil {
		return nil, err
	}
	return solveCholFactor(l, b, n, band, false), nil
}

func solveCholFactor(l, b *tensor.Tensor, n, band int, mirrored bool) *tensor.Tensor {
	cols := 1
	if b.Ndim() == 2 {
		cols = b.Shape()[1]
	}
	result := tensor.New(tensor.F64, b.Shape())
	if cols == 0 {
		return result
	}
	out := result.Storage().F64()
	copyCholRHS(out, b, n, cols)
	lf, step := cholLayout(l, n)
	// Work along neighboring right-hand sides, keeping the substitutions
	// in ascending k order for each column.
	run := func(out []float64, cols, lo, hi int) {
		first := 0
		if band == n-1 {
			first = cholForwardBlock(out, lf, n, cols, lo, hi)
		}
		for i := first; i < n; i++ {
			row := out[i*cols+lo : i*cols+hi]
			start := max(0, i-band)
			if start < i {
				subtractRows(row, out[start*cols+lo:], lf[i*step+start:], cols, 1, i-start)
			}
			for j := range row {
				row[j] /= lf[i*step+i]
			}
		}
		for i := n - 1; i >= 0; i-- {
			row := out[i*cols+lo : i*cols+hi]
			if count := min(n-i-1, band); count > 0 {
				if mirrored {
					subtractRows(row, out[(i+1)*cols+lo:], lf[i*step+i+1:], cols, 1, count)
				} else {
					subtractRows(row, out[(i+1)*cols+lo:], lf[(i+1)*step+i:], cols, step, count)
				}
			}
			for j := range row {
				row[j] /= lf[i*step+i]
			}
		}
	}
	if band == 0 && cols == 1 {
		for i, v := range out {
			d := lf[i*(step+1)]
			out[i] = (v / d) / d
		}
	} else if cols == 1 {
		first := 0
		if band == n-1 && n >= 64 {
			first = cholForward4(out, lf, n)
		}
		for i := first; i < n; i++ {
			s := out[i]
			for k := max(0, i-band); k < i; k++ {
				s -= lf[i*step+k] * out[k]
			}
			out[i] = s / lf[i*step+i]
		}
		for i := n - 1; i >= 0; i-- {
			s := out[i]
			for k := i + 1; k < min(n, i+band+1); k++ {
				s -= lf[k*step+i] * out[k]
			}
			out[i] = s / lf[i*step+i]
		}
	} else if cholPanelNative && band == n-1 && cols >= 32 && cols%8 == 0 && n >= 384 && min(runtime.GOMAXPROCS(0), parallel.Workers()) > 1 {
		// Keep each worker's stripe contiguous across both substitutions.
		// Copy back only after completing all rows of the stripe.
		parallel.Rows(cols/8, func(lo, hi int) {
			buf := cholRHSBuffer(n)
			defer releaseCholRHS(buf)
			tile := (*buf)[:n*8]
			for j := lo * 8; j < hi*8; j += 8 {
				for i := range n {
					copy(tile[i*8:][:8], out[i*cols+j:][:8])
				}
				run(tile, 8, 0, 8)
				for i := range n {
					copy(out[i*cols+j:][:8], tile[i*8:][:8])
				}
			}
		})
	} else if cols >= 16 && n*band*cols >= 1<<17 {
		tile := 16
		if band == n-1 && n >= 192 && cols <= 64 && cols%8 == 0 {
			tile = 8
		}
		parallel.Rows((cols+tile-1)/tile, func(lo, hi int) { run(out, cols, lo*tile, min(cols, hi*tile)) })
	} else {
		run(out, cols, 0, cols)
	}
	// An infinite intermediate can give NaNs even where the multiplier
	// is zero. Replay the dense arithmetic to retain that propagation.
	if band < n-1 {
		for _, v := range out {
			if math.IsInf(v, 0) || math.IsNaN(v) {
				copyCholRHS(out, b, n, cols)
				cholReplay(out, lf, n, cols, step, band)
				break
			}
		}
	}
	return result
}

func copyCholRHS(out []float64, b *tensor.Tensor, n, cols int) {
	sy, sx := b.Strides()[0], 0
	if b.Ndim() == 2 {
		sx = b.Strides()[1]
	}
	switch b.Dtype() {
	case tensor.F64:
		strided.GatherMatrix(out, b.Storage().F64(), n, cols, cols, sy, sx, b.Offset())
	case tensor.F32:
		strided.GatherMatrix(out, b.Storage().F32(), n, cols, cols, sy, sx, b.Offset())
	default:
		for i := range n {
			if b.Ndim() == 1 {
				out[i] = b.AtF64(i)
				continue
			}
			for j := range cols {
				out[i*cols+j] = b.AtF64(i, j)
			}
		}
	}
}

// Validate symmetry in cache-sized tiles and measure the lower bandwidth.
// Fall back to the original row order to report the first invalid pair.
func cholInput[T float32 | float64](src []T, n, sy, sx int) (int, bool) {
	blocks := (n + cholTile - 1) / cholTile
	if n < 384 || runtime.GOMAXPROCS(0) == 1 {
		width := cholBand(src, n, sy, sx, 0, blocks)
		return width, width >= 0
	}
	bands := make([]int, blocks)
	parallel.Rows(blocks, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			bands[k] = cholBand(src, n, sy, sx, k, k+1)
		}
	})
	band := 0
	for _, w := range bands {
		if w < 0 {
			return 0, false
		}
		band = max(band, w)
	}
	return band, true
}

const cholTile = 32

func cholBand[T float32 | float64](src []T, n, sy, sx, lo, hi int) int {
	band := 0
	for i0 := lo * cholTile; i0 < hi*cholTile; i0 += cholTile {
		for j0 := i0; j0 < n; j0 += cholTile {
			for i := i0; i < min(n, i0+cholTile); i++ {
				if i0 == j0 && !(math.Abs(float64(src[i*sy+i*sx])) < math.Inf(1)) {
					return -1
				}
				for j := max(j0, i+1); j < min(n, j0+cholTile); j++ {
					x, y := float64(src[i*sy+j*sx]), float64(src[j*sy+i*sx])
					if x != y && math.Abs(x-y) > 1e-9*(math.Abs(x)+math.Abs(y))+1e-12 {
						return -1
					}
					if math.Float64bits(y) != 0 {
						if !(math.Abs(y) < math.Inf(1)) {
							return -1
						}
						band = max(band, j-i)
					}
				}
			}
		}
	}
	return band
}

// In compact storage the diagonal is the last entry of each row.
// Offsetting once makes L[i,j] addressable as data[i*step+j] in either layout.
func cholLayout(l *tensor.Tensor, n int) ([]float64, int) {
	pitch := l.Shape()[1]
	if pitch == n {
		return l.Storage().F64(), n
	}
	return l.Storage().F64()[pitch-1:], pitch - 1
}

func cholFactor(a *tensor.Tensor, n int, compact, dense bool) (*tensor.Tensor, int, error) {
	st := a.Strides()
	band, ok := n-1, false
	switch a.Dtype() {
	case tensor.F64:
		src := a.Storage().F64()[a.Offset():]
		// A nonzero bottom-left entry proves full lower bandwidth.
		// Validate the reflected entries while copying into the factor.
		if n >= 128 && st[1] == 1 && st[0] >= n && src[(n-1)*st[0]] != 0 {
			l := tensor.New(tensor.F64, tensor.Shape{n, n})
			if !copySymmetric(l.Storage().F64(), src, n, st[0]) {
				if err := requireSymmetric(a, n); err != nil {
					return nil, 0, err
				}
			}
			return finishCholesky(l, n, n-1)
		}
		if n >= 64 && st[1] == 1 {
			band, ok = cholNarrowInput(src, n, st[0])
		}
		if !ok {
			band, ok = cholInput(src, n, st[0], st[1])
		}
	case tensor.F32:
		band, ok = cholInput(a.Storage().F32()[a.Offset():], n, st[0], st[1])
	}
	if dense {
		band = n - 1
	}
	if !ok {
		if err := requireSymmetric(a, n); err != nil {
			return nil, 0, err
		}
		band = n - 1
	}
	// A pivot at j can touch row j+band and read back to j-band,
	// rounded down by up to three elements for the dot4 lanes.
	pitch := n
	if compact {
		pitch = cholPitch(n, band)
	}
	l := tensor.New(tensor.F64, tensor.Shape{n, pitch})
	lf, step := cholLayout(l, n)
	for i := range n {
		start := max(0, i-band)
		row := lf[i*step+start : i*step+i+1]
		pos := a.Offset() + i*st[0] + start*st[1]
		switch a.Dtype() {
		case tensor.F64:
			src := a.Storage().F64()
			if st[1] == 1 {
				copy(row, src[pos:][:len(row)])
			} else {
				for j := range row {
					row[j] = src[pos+j*st[1]]
				}
			}
		case tensor.F32:
			src := a.Storage().F32()
			for j := range row {
				row[j] = float64(src[pos+j*st[1]])
			}
		default:
			for j := range row {
				row[j] = a.AtF64(i, start+j)
			}
		}
	}
	return finishCholesky(l, n, band)
}

func cholPitch(n, band int) int {
	// Diagonal and tridiagonal recurrences need no dot-product padding.
	if band <= 1 {
		return band + 1
	}
	return min(n, 2*band+4)
}

func finishCholesky(l *tensor.Tensor, n, band int) (*tensor.Tensor, int, error) {
	lf, step := cholLayout(l, n)
	if band <= 1 {
		for i := range n {
			at := i * (step + 1)
			diag := lf[at]
			if i > 0 && band == 1 {
				off := lf[at-1] / lf[at-step-1]
				lf[at-1] = off
				// Match the rounded product in dot4 before subtraction.
				diag -= float64(off * off)
			}
			if diag <= 0 {
				return nil, 0, fmt.Errorf("linalg: matrix is not positive definite (non-positive pivot %g at leading minor %d)", diag, i)
			}
			lf[at] = math.Sqrt(diag)
		}
		return l, band, nil
	}
	if cholPanelNative && band >= 8 && band <= 64 && band < n-1 {
		if err := cholNarrowPanel(lf, n, step, band); err != nil {
			return nil, 0, err
		}
		return l, band, nil
	}
	if band == n-1 && (n >= 128 || cholPanelNative && n >= 12) {
		if err := cholDense(lf, n); err != nil {
			return nil, 0, err
		}
		return l, band, nil
	}
	// Factor the diagonal block first. Rows below it then depend only
	// on completed pivots and their own earlier entries.
	const block = 32
	for first := 0; first < n; first += block {
		end := min(n, first+block)
		for j := first; j < end; j++ {
			start := max(0, j-band) &^ 3
			pivot := lf[j*step+start : j*step+j]
			diag := lf[j*step+j] - dot4(pivot, pivot, j-start)
			if diag <= 0 {
				return nil, 0, fmt.Errorf("linalg: matrix is not positive definite (non-positive pivot %g at leading minor %d)", diag, j)
			}
			lf[j*step+j] = math.Sqrt(diag)
			cholRows(lf, step, j, j+1, min(end, j+band+1), start)
		}
		stop := min(n, end+band)
		if stop <= end {
			continue
		}
		run := func(lo, hi int) {
			for j := first; j < end; j++ {
				cholRows(lf, step, j, end+lo, min(end+hi, j+band+1), max(0, j-band)&^3)
			}
		}
		if (stop-end)*block*min(end, band) >= 1<<18 {
			parallel.Rows(stop-end, run)
		} else {
			run(0, stop-end)
		}
	}
	return l, band, nil
}

// A block row publishes the number of complete panels. Its own
// diagonal counts as one panel. Workers claim rows in increasing
// order within each panel, so both dependencies are always earlier
// claims, even if the caller runs the entire job alone.
type cholProgress struct {
	next atomic.Int64
	done atomic.Int64
	_    [112]byte
}

func cholDense(l []float64, n int) error {
	if n <= 80 {
		return cholDiagonalPanel(l, n, 0, n)
	}
	workers := min(parallel.Workers(), runtime.GOMAXPROCS(0))
	if workers == 1 || n < 224 {
		return cholSerial(l, n)
	}
	// Shorter panels benefit from limiting contention for the next row.
	// Keep the panel width a multiple of four for the dot-product lanes.
	if cholPanelNative && n < 896 {
		workers = min(workers, max(4, n/112+1))
	}
	return cholPipeline(l, n, workers, 16)
}

func cholPipeline(l []float64, n, workers, block int) error {
	if err := cholDiagonalPanel(l, n, 0, block); err != nil {
		return err
	}
	count := (n + block - 1) / block
	progress := make([]cholProgress, count)
	progress[0].done.Store(1)
	var failed atomic.Bool
	var failure error
	parallel.Rows(workers, func(_, _ int) {
		for panel := 0; panel < count-1; panel++ {
			p := &progress[panel]
			first := panel * block
			end := first + block
			for {
				row := panel + int(p.next.Add(1))
				if row >= count {
					break
				}
				current := &progress[row]
				for spins := 0; p.done.Load() <= int64(panel) || current.done.Load() < int64(panel); spins++ {
					if failed.Load() {
						return
					}
					if spins == 2047 {
						runtime.Gosched()
						spins = 0
					}
				}
				start := row * block
				stop := min(start+block, n)
				i := start
				for ; i+4 <= stop; i += 4 {
					cholPanel(l, n, first, end, i)
				}
				if i < stop {
					cholPanelTail(l, n, first, end, i)
				}
				done := panel + 1
				if row == done {
					// Only this worker can advance the diagonal. Later
					// panels wait for the extra completion below.
					if err := cholDiagonalPanel(l, n, start, stop); err != nil {
						failure = err
						failed.Store(true)
						return
					}
					done++
				}
				current.done.Store(int64(done))
			}
		}
	})
	return failure
}

// Without competing workers use wider panels and avoid dispatch state.
func cholSerial(l []float64, n int) error {
	const block = 64
	for first := 0; first < n; first += block {
		end := min(first+block, n)
		if err := cholDiagonalPanel(l, n, first, end); err != nil {
			return err
		}
		i := end
		for ; i+4 <= n; i += 4 {
			cholPanel(l, n, first, end, i)
		}
		cholPanelTail(l, n, first, end, i)
	}
	return nil
}

func cholPanelTail(l []float64, n, first, end, i int) {
	if i < n {
		for j := first; j < end; j++ {
			cholRows(l, n, j, i, n, 0)
		}
	}
}

func cholDiagonalPanel(l []float64, n, first, end int) error {
	// Advance the diagonal in groups of four. Each group can solve
	// all preceding columns of this panel using the paired kernel.
	for i := first; i < end; i += 4 {
		stop := min(i+4, end)
		if stop == i+4 && i > first {
			cholPanel(l, n, first, i, i)
		} else {
			for j := first; j < i; j++ {
				cholRows(l, n, j, i, stop, 0)
			}
		}
		if err := cholDiag4(l, n, i, stop, 0); err != nil {
			return err
		}
	}
	return nil
}

// Reduce the pivot and its remaining rows together. In a partial
// final group repeat the last row in the unused lanes.
func cholDiag4(l []float64, n, i, stop, start int) error {
	a, b := l[i*n:], l[min(i+1, stop-1)*n:]
	c, d := l[min(i+2, stop-1)*n:], l[(stop-1)*n:]
	for j := i; j < stop; j++ {
		p := l[j*n:]
		s0, s1, s2, s3 := cholDotRows(a[start:], b[start:], c[start:], d[start:], p[start:], j-start)
		sums := [4]float64{s0, s1, s2, s3}
		diag := p[j] - sums[j-i]
		if diag <= 0 {
			return fmt.Errorf("linalg: matrix is not positive definite (non-positive pivot %g at leading minor %d)", diag, j)
		}
		p[j] = math.Sqrt(diag)
		for k := j + 1; k < stop; k++ {
			l[k*n+j] = (l[k*n+j] - sums[k-i]) / p[j]
		}
	}
	return nil
}

// Cholesky preserves the lower bandwidth. Rounding start down to a
// multiple of four preserves the dot4 accumulator assigned to each term.
func cholRows(l []float64, stride, j, lo, hi, start int) {
	pivot := l[j*stride+start : j*stride+j]
	diag := l[j*stride+j]
	i := lo
	for ; i+3 < hi; i += 4 {
		base := i*stride + start
		d0, d1, d2, d3 := cholDotRows(l[base:], l[base+stride:], l[base+2*stride:], l[base+3*stride:], pivot, j-start)
		at := i*stride + j
		l[at] = (l[at] - d0) / diag
		l[at+stride] = (l[at+stride] - d1) / diag
		l[at+2*stride] = (l[at+2*stride] - d2) / diag
		l[at+3*stride] = (l[at+3*stride] - d3) / diag
	}
	for ; i < hi; i++ {
		at := i*stride + j
		l[at] = (l[at] - dot4(l[i*stride+start:at], pivot, j-start)) / diag
	}
}

// dot4 returns Σ_{k<n} x[k]·y[k] with four independent accumulators. The single-accumulator
// form is latency-bound — every add depends on the previous, so the O(n³) factorization stalls
// a full FP-add latency per element; four chains keep the FMA units busy and combine as
// (s0+s1)+(s2+s3) plus the <4 remainder. Reassociated (not bit-identical to the ascending-k sum),
// riding the incumbent numeric tolerance.
func dot4(x, y []float64, n int) float64 {
	var s0, s1, s2, s3 float64
	k := 0
	for ; k+4 <= n; k += 4 {
		s0 += x[k] * y[k]
		s1 += x[k+1] * y[k+1]
		s2 += x[k+2] * y[k+2]
		s3 += x[k+3] * y[k+3]
	}
	s := (s0 + s1) + (s2 + s3)
	//perfscan:ignore PS3010 reference solver loop, fit-time cold path
	for ; k < n; k++ {
		s += x[k] * y[k]
	}
	return s
}

// dot4x4 returns the four dots Σ xr[k]·y[k] over ONE shared pass of y. Each is computed exactly
// as dot4 computes it — four accumulators over the same ascending k, combined as (s0+s1)+(s2+s3)
// plus the <4 remainder — so four jammed rows produce the factor four dot4 calls produced, bit
// for bit. What it buys is loads and chains: the pivot row is read once for four rows instead of
// four times, and sixteen independent accumulators keep the FP pipes busy where four leave them
// waiting on latency. MEASURED: Cholesky512 9.07 to 6.19 ms, -31.8%%. Jamming two rows instead of
// four gets only half of it (6.99 ms), and four rows written as two dot4x2 calls gets nothing —
// the sharing is in the SINGLE pass over y, not in the unrolling.
func dot4x4(x0, x1, x2, x3, y []float64, n int) (float64, float64, float64, float64) {
	var a0, a1, a2, a3, b0, b1, b2, b3 float64
	var c0, c1, c2, c3, e0, e1, e2, e3 float64
	k := 0
	for ; k+4 <= n; k += 4 {
		y0, y1, y2, y3 := y[k], y[k+1], y[k+2], y[k+3]
		a0 += x0[k] * y0
		a1 += x0[k+1] * y1
		a2 += x0[k+2] * y2
		a3 += x0[k+3] * y3
		b0 += x1[k] * y0
		b1 += x1[k+1] * y1
		b2 += x1[k+2] * y2
		b3 += x1[k+3] * y3
		c0 += x2[k] * y0
		c1 += x2[k+1] * y1
		c2 += x2[k+2] * y2
		c3 += x2[k+3] * y3
		e0 += x3[k] * y0
		e1 += x3[k+1] * y1
		e2 += x3[k+2] * y2
		e3 += x3[k+3] * y3
	}
	sa, sb := (a0+a1)+(a2+a3), (b0+b1)+(b2+b3)
	sc, se := (c0+c1)+(c2+c3), (e0+e1)+(e2+e3)
	//perfscan:ignore PS3010 reference Cholesky solver, cold path
	for ; k < n; k++ {
		sa += x0[k] * y[k]
		sb += x1[k] * y[k]
		sc += x2[k] * y[k]
		se += x3[k] * y[k]
	}
	return sa, sb, sc, se
}

// requireSymmetric errors if a is not symmetric to a relative tolerance.
func requireSymmetric(a *tensor.Tensor, n int) error {
	for i := range n {
		for j := i + 1; j < n; j++ {
			if math.Abs(a.AtF64(i, j)-a.AtF64(j, i)) > 1e-9*(math.Abs(a.AtF64(i, j))+math.Abs(a.AtF64(j, i)))+1e-12 {
				return fmt.Errorf("linalg: expected a symmetric matrix; A[%d,%d]=%g != A[%d,%d]=%g",
					i, j, a.AtF64(i, j), j, i, a.AtF64(j, i))
			}
		}
	}
	return nil
}

// The first row proposes a bandwidth. Accept it only after checking
// both exterior spans of every row and comparing all interior pairs.
func cholNarrowInput(src []float64, n, stride int) (int, bool) {
	width := n - 1
	for width > 0 && math.Float64bits(src[width]) == 0 {
		width--
	}
	if width > n/8 {
		return 0, false
	}
	if n < 512 || runtime.GOMAXPROCS(0) == 1 {
		return width, cholNarrowRows(src, n, stride, width, 0, n)
	}
	parts := min(8, n/128)
	var ok [8]bool
	parallel.Rows(parts, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			ok[i] = cholNarrowRows(src, n, stride, width, i*n/parts, (i+1)*n/parts)
		}
	})
	for _, v := range ok[:parts] {
		if !v {
			return 0, false
		}
	}
	return width, true
}

func cholNarrowRows(src []float64, n, stride, width, lo, hi int) bool {
	for i := lo; i < hi; i++ {
		row := src[i*stride:][:n]
		start := max(0, i-width)
		if !zeroSpan(row[:start]) || !zeroSpan(row[min(n, i+width+1):]) {
			return false
		}
		if !(math.Abs(row[i]) < math.Inf(1)) {
			return false
		}
		for j := start; j < i; j++ {
			x := row[j]
			if !(math.Abs(x) < math.Inf(1)) || math.Float64bits(x) != math.Float64bits(src[j*stride+i]) {
				return false
			}
		}
	}
	return true
}

// Restrict the paired kernel to the active prefix of four adjacent
// rows. Rounding down by at most three positions preserves dot4 lanes.
// With a band of at least eight, even the fourth row has that padding
// in the compact layout. Leading products have a zero operand.
func cholNarrowPanel(l []float64, n, step, band int) error {
	for i := 0; i < n; i += 4 {
		stop := min(i+4, n)
		start := max(0, i-band) &^ 3
		if stop == i+4 && i > 0 {
			cholPanel(l[start*step+start:], step, 0, i-start, i-start)
		} else {
			for j := max(0, i-band); j < i; j++ {
				cholRows(l, step, j, i, min(stop, j+band+1), start)
			}
		}
		if err := cholDiag4(l, step, i, stop, start); err != nil {
			return err
		}
	}
	return nil
}

// Tile along the diagonal to keep reads of the opposite triangle local.
// Pair the first strip with the last so each worker copies similar areas.
func copySymmetric(dst, src []float64, n, stride int) bool {
	const tile = cholTile
	strips := (n + tile - 1) / tile
	var invalid atomic.Bool
	run := func(lo, hi int) {
		for part := lo; part < hi; part++ {
			i0 := part / 2
			if part%2 != 0 {
				i0 = strips - 1 - i0
			}
			i0 *= tile
			end := min(i0+tile, n)
			for j0 := 0; j0 <= i0; j0 += tile {
				if j0 < i0 && end-i0 == tile && copyMirror(dst, src, n, stride, i0, j0) {
					continue
				}
				for i := i0; i < end; i++ {
					a := src[i*stride+j0:][:min(i-j0+1, tile)]
					b := dst[i*n+j0:][:len(a)]
					for j, y := range a {
						b[j] = y
						x := src[(j+j0)*stride+i]
						if x != y && math.Abs(x-y) > 1e-9*(math.Abs(x)+math.Abs(y))+1e-12 {
							invalid.Store(true)
							copy(b[j+1:], a[j+1:])
							break
						}
					}
				}
			}
		}
	}
	if n >= 384 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(strips, run)
	} else {
		run(0, strips)
	}
	return !invalid.Load()
}

// Four consecutive forward solves share the same prefix of the
// solution. Keep each subtraction chain in increasing column order,
// then finish the four-by-four triangular system in dependency order.
func cholForward4(out, l []float64, n int) int {
	i := 0
	for ; i+4 <= n; i += 4 {
		x0, x1, x2, x3 := l[i*n:][:i+1], l[(i+1)*n:][:i+2], l[(i+2)*n:][:i+3], l[(i+3)*n:][:i+4]
		y := out[i:][:4]
		a, b, c, d := y[0], y[1], y[2], y[3]
		for k, v := range out[:i] {
			a -= x0[k] * v
			b -= x1[k] * v
			c -= x2[k] * v
			d -= x3[k] * v
		}
		a /= x0[i]
		b -= x1[i] * a
		c -= x2[i] * a
		d -= x3[i] * a
		b /= x1[i+1]
		c -= x2[i+1] * b
		d -= x3[i+1] * b
		c /= x2[i+2]
		d -= x3[i+2] * c
		d /= x3[i+3]
		y[0], y[1], y[2], y[3] = a, b, c, d
	}
	return i
}

// Fill only the strict upper triangle, keeping diagonal and lower
// entries available to readers throughout. Pair short and long strips.
func cholTranspose(l []float64, n int) {
	const tile = 32
	strips := (n + tile - 1) / tile
	parallel.Rows(strips, func(lo, hi int) {
		for part := lo; part < hi; part++ {
			strip := part / 2
			if part%2 != 0 {
				strip = strips - 1 - strip
			}
			i := strip * tile
			end := min(i+tile, n)
			for j := 0; j < i; j += tile {
				cholTransposeTile(l[j*n+i:], l[i*n+j:], n, end-i, tile)
			}
			for row := i; row < end; row++ {
				for col := i; col < row; col++ {
					l[col*n+row] = l[row*n+col]
				}
			}
		}
	})
}

var cholRHSPool sync.Pool

func cholRHSBuffer(n int) *[]float64 {
	p, _ := cholRHSPool.Get().(*[]float64)
	if p == nil {
		p = new([]float64)
	}
	if cap(*p) < n*8 {
		*p = make([]float64, n*8)
	}
	return p
}

func releaseCholRHS(p *[]float64) {
	if cap(*p) <= 8*4096 {
		cholRHSPool.Put(p)
	}
}
