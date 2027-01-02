package classic

import (
	"fmt"
	"math"
)

// KMeansCSR runs [KMeans] directly on compressed sparse rows with dense
// initial centers. Centers are returned in initialization order. Equal
// scores choose the lowest index and empty clusters keep their centers.
// Features and initial centers must be finite.
func KMeansCSR(x CSR, init [][]float64, maxIter int) ([][]float64, []int, error) {
	n, k := len(x.RowPtr)-1, len(init)
	if n <= 0 || k == 0 {
		return nil, nil, fmt.Errorf("classic: kmeans needs data and init centers")
	}
	if _, err := x.validate(); err != nil {
		return nil, nil, err
	}
	return x.kmeansValidated(init, maxIter, nil)
}

// The caller has validated x and supplied nonempty samples and centers.
// A mixture fit can also lend its row headers for a full matrix.
func (x CSR) kmeansValidated(init [][]float64, maxIter int, rows [][]float64) ([][]float64, []int, error) {
	n, k, d := len(x.RowPtr)-1, len(init), x.Cols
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
		if rows == nil {
			rows = make([][]float64, n)
			for i := range rows {
				rows[i] = x.Values[i*d:][:d:d]
			}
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
	p := &indexedLloyd{csr: x, changed: make([]bool, len(centers))}
	n := len(labels)
	p.unit = uint64(n) <= 1<<53 && unitEntries(x.Values)
	if steps > 1 {
		p.groupCSR()
	}
	if p.period > 0 {
		n = p.period
	} else if p.reps != nil {
		n = len(p.reps)
	}
	p.prior = make([]int, n)
	for i := range p.prior {
		p.prior[i] = -1
	}
	lloydRun(nil, centers, labels[:n], x.Cols, steps, p)
	if p.period > 0 {
		for i := n; i < len(labels); i += n {
			copy(labels[i:], labels[:n])
		}
		return
	}
	// First occurrences are numbered in input order. Expand backwards
	// so the compact label survives until its last use.
	for i := len(p.owner) - 1; i >= 0; i-- {
		labels[i] = labels[p.owner[i]]
	}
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
	if p.period > 0 {
		p.addCycles(labels, counts, sums)
		return
	}
	if p.accumulateCSR(labels, counts, sums) {
		return
	}
	for i := range len(x.RowPtr) - 1 {
		id := i
		if p.owner != nil {
			id = p.owner[i]
		}
		c := labels[id]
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

func lloydCompress(x, centers [][]float64) *CSR {
	for _, row := range centers {
		for _, v := range row {
			if !(math.Abs(v) <= 1e140) {
				return nil
			}
		}
	}
	return compressSparseRows(x)
}
