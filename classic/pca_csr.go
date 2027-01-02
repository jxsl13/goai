package classic

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
)

// FitCSR computes the top ncomp components of centered samples in
// compressed sparse row format. Missing entries are zeros. The model
// retains dense means and components in the original feature order.
//
// The eigensolve uses the smaller of the sample and active feature
// counts. Weak or null directions in a wide matrix can require a dense
// QR factorization of the active features. As with Fit, signs and bases
// for repeated eigenvalues may differ between solvers.
func (p *PCA) FitCSR(x CSR, ncomp int) error {
	n, d := len(x.RowPtr)-1, x.Cols
	if n < 2 || ncomp < 1 || ncomp > d || d > math.MaxInt/8/ncomp || d > math.MaxInt/32 {
		return fmt.Errorf("classic: invalid CSR PCA dimensions or component count")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	if len(x.Values)/n == d {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*d:][:d:d]
		}
		return p.Fit(rows, ncomp)
	}
	var fit PCA
	if err := fit.fitSparsePCA(x, ncomp); err != nil {
		return err
	}
	*p = fit
	return nil
}

func (p *PCA) fitSparsePCA(x CSR, k int) error {
	n, d := len(x.RowPtr)-1, x.Cols
	count := make([]int, d)
	mean := make([]float64, d)
	for i, j := range x.ColInd {
		v := x.Values[i]
		if v != 0 {
			mean[j] += v
			count[j]++
		}
	}
	// Rank nonempty features, placing frequently observed ones first.
	// Center those explicitly, so a nearly constant large offset cannot
	// cancel its variance in a difference of two raw moments.
	active := make([]int, 0, min(d, len(x.Values)))
	for j, c := range count {
		if c > n/2 {
			active = append(active, j)
		}
		mean[j] /= float64(n)
	}
	common := len(active)
	for j, c := range count {
		if c > 0 && c <= n/2 {
			active = append(active, j)
		}
	}
	p.Mean = mean
	a := len(active)
	size := min(n, a)
	if size > 0 && size > math.MaxInt/32/size {
		return fmt.Errorf("classic: CSR PCA Gram matrix too large")
	}
	if a == 0 {
		p.ExplainedVariance = make([]float64, k)
		p.Components = nbMatrix(k, d)
		for i := range k {
			p.Components[i][i] = 1
		}
		return nil
	}
	if a > n {
		if k < n && p.sparseSampleGram(x, k, count) {
			return nil
		}
		// Back-projection cannot recover null directions. Use the same
		// Householder reduction as the dense solver, omitting empty columns.
		if a > math.MaxInt/8/n {
			return fmt.Errorf("classic: CSR PCA QR matrix too large")
		}
		be, ok := backend.Get(backend.CPU)
		if !ok {
			return fmt.Errorf("classic: cpu backend unavailable")
		}
		data := make([]float64, n*a)
		for i, j := range active {
			count[j] = i
		}
		for i := range n {
			row := data[i*a:][:a]
			for h, j := range active {
				row[h] = -mean[j]
			}
			q := x.row(i)
			for h, j := range q.cols {
				if q.vals[h] != 0 {
					row[count[j]] += q.vals[h]
				}
			}
		}
		if err := p.fitWideQR(backend.NewContext().WithBackend(be), data, n, a, min(k, a)); err != nil {
			return err
		}
	} else {
		cov := p.sparseFeatureGram(x, active, common, count)
		p.ExplainedVariance, p.Components = pcaFromLower(cov, n, min(a, k))
	}
	for i, v := range p.ExplainedVariance {
		p.ExplainedVariance[i] = max(0, v)
	}
	if a == d && (common == 0 || common == a) {
		return nil
	}
	components := nbMatrix(k, d)
	for i, v := range p.Components {
		for h, j := range active {
			components[i][j] = v[h]
		}
	}
	if k > a {
		p.ExplainedVariance = append(p.ExplainedVariance, make([]float64, k-a)...)
		clear(count)
		for _, j := range active {
			count[j] = 1
		}
		for j, c := range count {
			if c == 0 {
				components[a][j] = 1
				a++
				if a == k {
					break
				}
			}
		}
	}
	p.Components = components
	return nil
}

// For a column with at most half the rows populated the raw second
// moment is at least twice the squared mean (Cauchy-Schwarz).
// Accumulate sparse outer products and center these columns once.
func (p *PCA) sparseFeatureGram(x CSR, active []int, common int, index []int) [][]float64 {
	n, a := len(x.RowPtr)-1, len(active)
	for i, j := range active {
		index[j] = i
	}
	gram := pcaLower(a)
	dense := make([]float64, common)
	sums := make([]float64, common)
	if common == 0 && a == x.Cols {
		// Original column indices already address the lower triangle.
		for i := range n {
			q := x.row(i)
			for h, j := range q.cols {
				row, v := gram[j], q.vals[h]
				for l, c := range q.cols[:h+1] {
					row[c] += v * q.vals[l]
				}
			}
		}
	} else {
		for i := range n {
			q := x.row(i)
			for h, j := range active[:common] {
				dense[h] = -p.Mean[j]
			}
			for h, j := range q.cols {
				if index[j] < common && q.vals[h] != 0 {
					dense[index[j]] += q.vals[h]
				}
			}
			for h, v := range dense {
				sums[h] += v
				row := gram[h]
				for l, u := range dense[:h+1] {
					row[l] += v * u
				}
			}
			for h, j := range q.cols {
				r, v := index[j], q.vals[h]
				if r < common || v == 0 {
					continue
				}
				row := gram[r]
				for l, u := range dense {
					row[l] += v * u
				}
				for l, c := range q.cols[:h+1] {
					if s := index[c]; s >= common && q.vals[l] != 0 {
						row[s] += v * q.vals[l]
					}
				}
			}
		}
	}
	for h := common; h < a; h++ {
		row, m := gram[h], p.Mean[active[h]]
		for l, sum := range sums {
			row[l] -= m * sum
		}
		for l := common; l <= h; l++ {
			row[l] -= float64(n) * m * p.Mean[active[l]]
		}
	}
	return gram
}

// Accumulate the sample Gram matrix by feature. For sparse features,
// expanding (x_i-m)(x_j-m) gives a rank-two correction shared by
// every pair of rows. Dense features use centered products directly.
func (p *PCA) sparseSampleGram(x CSR, k int, count []int) bool {
	n := len(x.RowPtr) - 1
	total := 0
	for j, c := range count {
		total += c
		count[j] = total
	}
	ids := make([]int, total)
	values := make([]float64, total)
	for i := n - 1; i >= 0; i-- {
		q := x.row(i)
		for h, j := range q.cols {
			if v := q.vals[h]; v != 0 {
				count[j]--
				ids[count[j]], values[count[j]] = i, v
			}
		}
	}
	gram := pcaLower(n)
	shift := make([]float64, n)
	dense := make([]float64, n)
	var norm float64
	// Materialize only frequently occupied columns, one at a time.
	centered := func(lo, hi int, m float64) {
		for i := range dense {
			dense[i] = -m
		}
		for h := lo; h < hi; h++ {
			dense[ids[h]] += values[h]
		}
	}
	for j, lo := range count {
		hi := total
		if j+1 < len(count) {
			hi = count[j+1]
		}
		if hi == lo {
			continue
		}
		m := p.Mean[j]
		if hi-lo > n/2 {
			centered(lo, hi, m)
			for i, v := range dense {
				row := gram[i]
				for l, u := range dense[:i+1] {
					row[l] += v * u
				}
			}
			continue
		}
		norm += m * m
		for h := lo; h < hi; h++ {
			i, v := ids[h], values[h]
			shift[i] += m * v
			row := gram[i]
			for l := lo; l <= h; l++ {
				row[ids[l]] += v * values[l]
			}
		}
	}
	for i, row := range gram {
		for j := 0; j <= i; j++ {
			row[j] += (norm - shift[i]) - shift[j]
		}
	}
	vals, u := pcaFromLower(gram, n, k)
	if !strongPCA(vals, n, k) {
		return false
	}
	components := nbMatrix(k, x.Cols)
	for c, left := range u {
		row := components[c]
		end := total
		var sum, norm2 float64
		for _, v := range left {
			sum += v
		}
		for j := len(count) - 1; j >= 0; j-- {
			start, m := count[j], p.Mean[j]
			var dot float64
			if end-start > n/2 {
				centered(start, end, m)
				for i, v := range dense {
					dot += left[i] * v
				}
			} else {
				dot = -sum * m
				for h := start; h < end; h++ {
					dot += left[ids[h]] * values[h]
				}
			}
			row[j] = dot
			norm2 += dot * dot
			end = start
		}
		scale := 1 / math.Sqrt(norm2)
		for j := range row {
			row[j] *= scale
		}
	}
	p.Components, p.ExplainedVariance = components, vals
	return true
}

// Both Gram builders visit each pair in lower-triangle order.
// SymEigTop accepts these short rows even for a full spectrum.
func pcaLower(n int) [][]float64 {
	rows := make([][]float64, n)
	data := make([]float64, n*(n+1)/2)
	for i := range rows {
		rows[i] = data[: i+1 : i+1]
		data = data[i+1:]
	}
	return rows
}
