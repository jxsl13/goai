package classic

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// Store up to 32 ordered feature indices per sample. A larger count
// requests the ordinary solver without modifying the fitted model.
type olsRow struct {
	cols  [32]uint16
	count int
}

func (r *olsRow) scan(x []float64, target float64) {
	r.count = 0
	if !(math.Abs(target) < math.Inf(1)) {
		r.count = -1
		return
	}
	if nativeOLSScan(r, x) {
		return
	}
	for i := 0; i < len(x); {
		if i+8 <= len(x) {
			a := x[i : i+8]
			lo := math.Float64bits(a[0]) | math.Float64bits(a[1]) | math.Float64bits(a[2]) | math.Float64bits(a[3])
			hi := math.Float64bits(a[4]) | math.Float64bits(a[5]) | math.Float64bits(a[6]) | math.Float64bits(a[7])
			// Ignore the sign bit only. Subnormals are active features.
			if (lo|hi)<<1 == 0 {
				i += 8
				continue
			}
		}
		if v := x[i]; v != 0 {
			if r.count == len(r.cols) || !(math.Abs(v) < math.Inf(1)) {
				r.count = -1
				return
			}
			r.cols[r.count] = uint16(i)
			r.count++
		}
		i++
	}
}

func (r *olsRow) width() int {
	if r.count == 0 {
		return 0
	}
	return 1 + int(r.cols[r.count-1]-r.cols[0])
}

// Reuse index storage only. Scratch contains no training values or
// references to the caller's data and each fit owns its buffer.
var olsIndexPool = sync.Pool{New: func() any { return new([]olsRow) }}

func (m *LinearRegression) fitSparseRows(x [][]float64, y []float64, d int) (bool, error) {
	// Prefer the existing small sparse solver for scattered features.
	// Sampling only selects a kernel. The full scan validates every row.
	var probe olsRow
	for i := range 8 {
		j := i * len(x) / 8
		probe.scan(x[j], y[j])
		if probe.count < 0 || d <= olsGramLimit && probe.width() > 64 {
			return false, nil
		}
	}
	buf := olsIndexPool.Get().(*[]olsRow)
	if cap(*buf) < len(x) {
		*buf = make([]olsRow, len(x))
	}
	if cap(*buf) <= 16384 {
		defer olsIndexPool.Put(buf)
	}
	rows := (*buf)[:len(x)]
	scan := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			rows[i].scan(x[i], y[i])
		}
	}
	if len(x)*d >= 1<<17 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(x), scan)
	} else {
		scan(0, len(x))
	}
	width := 1
	for i := range rows {
		r := &rows[i]
		if r.count < 0 {
			return false, nil
		}
		width = max(width, r.width())
	}
	// No pair farther apart than width-1 occurs in an outer product.
	// Keep the intercept last, outside the band, so it creates no fill.
	g, err := newOLSGram(d, width)
	if err != nil {
		return true, err
	}
	for i := range rows {
		row, target := x[i], y[i]
		cols := rows[i].cols[:rows[i].count]
		if len(cols) > 1 && rows[i].width() == len(cols) {
			first := int(cols[0])
			g.addRun(first, row[first:first+len(cols)], target)
			g.rhs[d] += target
			continue
		}
		for a, index := range cols {
			j := int(index)
			v := row[j]
			base := g.base(j)
			for _, u := range cols[:a+1] {
				g.data[base+int(u)] += v * row[u]
			}
			g.sums[j] += v
			g.rhs[j] += v * target
		}
		g.rhs[d] += target
	}
	return true, g.solve(m, len(x))
}

// The last two rows hold feature totals and the right-hand side.
// In the full layout they share the padded stride of the Gram matrix.
type olsGramBuffer struct {
	data, sums, rhs []float64
	stride          int
	band            bool
}

func newOLSGram(d, width int) (olsGramBuffer, error) {
	band := width <= 64
	stride := width
	if !band {
		stride = (d + 5) &^ 3
	}
	pitch := max(stride, d+1)
	if stride <= 0 || pitch > math.MaxInt/16 || d > (math.MaxInt/8-2*pitch)/stride {
		return olsGramBuffer{}, fmt.Errorf("classic: regression matrix too large")
	}
	data := make([]float64, d*stride+2*pitch)
	return olsGramBuffer{data: data, sums: data[d*stride:][:d+1], rhs: data[d*stride+pitch:][:d+1], stride: stride, band: band}, nil
}

func (g *olsGramBuffer) base(j int) int {
	base := j * g.stride
	if g.band {
		base += g.stride - 1 - j
	}
	return base
}

// Consecutive columns make each prefix of the outer product contiguous.
func (g *olsGramBuffer) addRun(first int, vals []float64, target float64) {
	for a, v := range vals {
		j := first + a
		base := g.base(j) + first
		dst := g.data[base:][:a+1]
		for b, u := range vals[:a+1] {
			dst[b] += v * u
		}
		g.sums[j] += v
		g.rhs[j] += v * target
	}
}

func (g *olsGramBuffer) solve(m *LinearRegression, n int) error {
	d := len(g.rhs) - 1
	g.sums[d] = float64(n)
	if g.band {
		return m.solveBand(g.data[:d*g.stride], g.sums, g.rhs, g.stride)
	}
	return m.solveOLSGram(g.data, g.stride, d)
}

// Row i stores columns i-width+1 through i, with leading zero padding.
// Cholesky preserves this lower bandwidth. The final row and column
// correspond to the dense intercept and are handled separately.
func (m *LinearRegression) solveBand(data, sums, rhs []float64, width int) error {
	d := len(rhs) - 1
	for i := range d {
		start := max(0, i-width+1)
		base := i*width + width - 1 - i
		for j := start; j <= i; j++ {
			v := data[base+j]
			other := j*width + width - 1 - j
			for k := start; k < j; k++ {
				v -= data[base+k] * data[other+k]
			}
			if i == j {
				if v <= 0 {
					return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", v, i)
				}
				data[base+j] = math.Sqrt(v)
			} else {
				data[base+j] = v / data[other+j]
			}
		}
		// The intercept row and the forward substitution use the same
		// factor entries in increasing column order.
		v, b := sums[i], rhs[i]
		for j := start; j < i; j++ {
			v -= sums[j] * data[base+j]
			b -= rhs[j] * data[base+j]
		}
		sums[i] = v / data[base+i]
		rhs[i] = b / data[base+i]
	}
	pivot, b := sums[d], rhs[d]
	for j := range d {
		pivot -= sums[j] * sums[j]
		b -= sums[j] * rhs[j]
	}
	if pivot <= 0 {
		return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", pivot, d)
	}
	diag := math.Sqrt(pivot)
	bias := (b / diag) / diag
	coef := make([]float64, d)
	for i := d - 1; i >= 0; i-- {
		v := rhs[i]
		for j := i + 1; j < min(i+width, d); j++ {
			v -= data[j*width+width-1+i-j] * coef[j]
		}
		v -= sums[i] * bias
		coef[i] = v / data[i*width+width-1]
	}
	m.Coef, m.Intercept = coef, bias
	return nil
}
