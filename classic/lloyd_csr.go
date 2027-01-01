package classic

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// KMeansCSR runs [KMeans] directly on compressed sparse rows with dense
// initial centers. Centers are returned in initialization order. Equal
// scores choose the lowest index and empty clusters keep their centers.
// Features and initial centers must be finite.
func KMeansCSR(x CSR, init [][]float64, maxIter int) ([][]float64, []int, error) {
	n, k, d := len(x.RowPtr)-1, len(init), x.Cols
	if n <= 0 || k == 0 {
		return nil, nil, fmt.Errorf("classic: kmeans needs data and init centers")
	}
	if _, err := x.validate(); err != nil {
		return nil, nil, err
	}
	for _, row := range init {
		if len(row) != d {
			return nil, nil, fmt.Errorf("classic: kmeans init center width %d, want %d", len(row), d)
		}
		for _, v := range row {
			if !(math.Abs(v) < math.Inf(1)) {
				return nil, nil, fmt.Errorf("classic: nonfinite initial center")
			}
		}
	}
	if d > math.MaxInt/8/((k+7)&^7) {
		return nil, nil, fmt.Errorf("classic: kmeans centers too large")
	}
	centers := copyMatrix(init)
	labels := make([]int, n)
	if maxIter <= 0 || d == 0 {
		return centers, labels, nil
	}
	if k == 1 {
		clear(centers[0])
		for j, v := range x.Values {
			centers[0][x.ColInd[j]] += v
		}
		for j := range centers[0] {
			centers[0][j] /= float64(n)
		}
	} else if len(x.Values)/n == d && k <= lloydLimit && d <= 128 {
		// Canonical indices guarantee every row is full. Borrow the
		// contiguous values so no sparse indexing is necessary.
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*d:][:d:d]
		}
		lloydBounded(rows, centers, labels, d, maxIter)
	} else {
		x.lloyd(centers, labels, maxIter)
	}
	for _, row := range centers {
		for _, v := range row {
			if !(math.Abs(v) < math.Inf(1)) {
				return nil, nil, fmt.Errorf("classic: nonfinite centroid")
			}
		}
	}
	return centers, labels, nil
}

func (x *CSR) lloyd(centers [][]float64, labels []int, steps int) {
	p := &indexedLloyd{csr: x, changed: make([]bool, len(centers)), prior: make([]int, len(labels))}
	for i := range p.prior {
		p.prior[i] = -1
	}
	lloydRun(nil, centers, labels, x.Cols, steps, p)
}

// Only internally compressed copies use the pool. Never retain
// caller-supplied CSR slices or references to training rows.
var lloydRowsPool = sync.Pool{New: func() any { return new(CSR) }}

func releaseLloydRows(a *CSR) {
	if cap(a.Values) <= 1<<16 && cap(a.RowPtr) <= 1<<16 {
		lloydRowsPool.Put(a)
	}
}

// A sample only rejects dense candidates. Verify every row before
// switching away from the dense kernel, including the magnitude guard
// that keeps all products and centroid sums finite.
func lloydCompress(x, centers [][]float64) *CSR {
	n, d := len(x), len(x[0])
	var probe olsRow
	for i := range 8 {
		probe.scan(x[i*n/8], 0)
		if probe.count < 0 || probe.count > d/6 {
			return nil
		}
	}
	for _, row := range centers {
		for _, v := range row {
			if !(math.Abs(v) <= 1e140) {
				return nil
			}
		}
	}
	buf := olsIndexPool.Get().(*[]olsRow)
	if cap(*buf) < n {
		*buf = make([]olsRow, n)
	}
	if cap(*buf) <= 16384 {
		defer olsIndexPool.Put(buf)
	}
	idx := (*buf)[:n]
	parallel.Rows(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			idx[i].scan(x[i], 0)
		}
	})
	a := lloydRowsPool.Get().(*CSR)
	a.Cols = d
	if cap(a.RowPtr) < n+1 {
		a.RowPtr = make([]int, n+1)
	}
	a.RowPtr = a.RowPtr[:n+1]
	ptr := a.RowPtr
	for i := range idx {
		if idx[i].count < 0 {
			releaseLloydRows(a)
			return nil
		}
		ptr[i+1] = ptr[i] + idx[i].count
	}
	if ptr[n] > n*d/8 {
		releaseLloydRows(a)
		return nil
	}
	if cap(a.ColInd) < ptr[n] {
		a.ColInd = make([]int, ptr[n])
		a.Values = make([]float64, ptr[n])
	}
	a.ColInd = a.ColInd[:ptr[n]]
	a.Values = a.Values[:ptr[n]]
	for i, row := range x {
		for j, c := range idx[i].cols[:idx[i].count] {
			v := row[c]
			if math.Abs(v) > 1e140 {
				releaseLloydRows(a)
				return nil
			}
			a.ColInd[ptr[i]+j] = int(c)
			a.Values[ptr[i]+j] = v
		}
	}
	return a
}

// Eight independent centers share one input load. Feature order is
// unchanged and padding belongs to the private packed center array.
func (x *CSR) scoreCenters(dst, packed []float64, i int) {
	lo, hi := x.RowPtr[i], x.RowPtr[i+1]
	if lo == hi {
		clear(dst)
		return
	}
	if lloydPacked && (hi-lo) <= 1<<20/len(dst) {
		lloydSparseDots(&dst[0], &x.ColInd[lo], &packed[0], hi-lo, len(dst), &x.Values[lo])
		return
	}
	for c := 0; c < len(dst); c += 8 {
		var a, b, u, v, e, f, g, h float64
		for j := lo; j < hi; j++ {
			val := x.Values[j]
			w := packed[x.ColInd[j]*len(dst)+c:][:8]
			a += val * w[0]
			b += val * w[1]
			u += val * w[2]
			v += val * w[3]
			e += val * w[4]
			f += val * w[5]
			g += val * w[6]
			h += val * w[7]
		}
		*(*[8]float64)(dst[c:]) = [8]float64{a, b, u, v, e, f, g, h}
	}
}

// Subtracting a departing real-valued observation could change rounding.
// Rebuild just the affected clusters, in the original sample order.
func (p *indexedLloyd) updateSparse(labels, counts []int, sums []float64) {
	x := p.csr
	d := x.Cols
	for i, c := range labels {
		old := p.prior[i]
		if old == c {
			continue
		}
		if old >= 0 {
			p.changed[old] = true
		}
		p.prior[i] = c
		p.changed[c] = true
	}
	for c, dirty := range p.changed {
		if dirty {
			counts[c] = 0
			clear(sums[c*d:][:d])
		}
	}
	for i, c := range labels {
		if !p.changed[c] {
			continue
		}
		counts[c]++
		dst := sums[c*d:][:d]
		for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
			dst[x.ColInd[j]] += x.Values[j]
		}
	}
}
