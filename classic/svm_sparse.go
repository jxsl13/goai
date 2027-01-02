package classic

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// For dot kernels, each active feature contributes to a list of rows.
// Walking the features in ascending order preserves every reduction.
type svcSparse struct {
	merge        svcMerge
	x            *CSR
	offsets, ids []int
	values       []float64
	columns      map[int]int
}

func (m *SVC) sparseIndex(x [][]float64) *svcSparse {
	if m.forceScalarRBF || len(x) < 32 || len(x[0]) < 96 || len(x[0]) > binaryMaxFeatures {
		return nil
	}
	if m.cfg.kernel == SVMKernelRBF && len(x[0]) < svcMergeMin {
		return nil
	}
	a := compressSparseRows(x)
	if a == nil {
		return nil
	}
	p := newSparseSVCIndex(a, m.cfg.kernel)
	if m.cfg.kernel == SVMKernelRBF && a.Cols < 1536 && !p.merge.useDense(a.Cols) {
		releaseCompressedRows(a)
		return nil
	}
	return p
}

func newSparseSVCIndex(x *CSR, kernel SVMKernel) *svcSparse {
	p := &svcSparse{x: x}
	if kernel == SVMKernelRBF {
		p.merge = newSVCMerge(x)
		return p
	}
	// Do not allocate an offset for every possible feature of
	// an extremely wide CSR input. Materialize only occupied columns.
	cols := x.ColInd
	width := x.Cols
	if width > 4096 && width > len(cols) {
		p.columns = make(map[int]int)
		cols = make([]int, len(x.ColInd))
		for i, j := range x.ColInd {
			id, ok := p.columns[j]
			if !ok {
				id = len(p.columns)
				p.columns[j] = id
			}
			cols[i] = id
		}
		width = len(p.columns)
	}
	p.offsets = make([]int, width+1)
	for _, j := range cols {
		p.offsets[j]++
	}
	for j := 1; j < len(p.offsets); j++ {
		p.offsets[j] += p.offsets[j-1]
	}
	p.ids = make([]int, len(x.Values))
	p.values = make([]float64, len(x.Values))
	for i := len(x.RowPtr) - 2; i >= 0; i-- {
		for t := x.RowPtr[i]; t < x.RowPtr[i+1]; t++ {
			j := cols[t]
			p.offsets[j]--
			at := p.offsets[j]
			p.ids[at] = i
			p.values[at] = x.Values[t]
		}
	}
	return p
}

func (p *svcSparse) products(dst []float64, q csrRow) {
	if p.offsets == nil {
		for i := p.merge.distances(dst, q, 0); i < len(dst); i++ {
			dst[i] = svcMergeDistance(q, p.x.row(i))
		}
		return
	}
	clear(dst)
	for a, j := range q.cols {
		if p.columns != nil {
			id, ok := p.columns[j]
			if !ok {
				continue
			}
			j = id
		}
		v := q.vals[a]
		for t := p.offsets[j]; t < p.offsets[j+1]; t++ {
			dst[p.ids[t]] += v * p.values[t]
		}
	}
}

func (p *svcSparse) column(dst []float64, i int, m *SVC) {
	q := p.x.row(i)
	if m.cfg.kernel == SVMKernelRBF && len(dst) >= 512 && !p.merge.serial(len(dst)) && len(p.x.Values) >= 8192 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(dst), func(lo, hi int) {
			for j := lo + p.merge.distances(dst[lo:hi], q, lo); j < hi; j++ {
				dst[j] = svcMergeDistance(q, p.x.row(j))
			}
		})
	} else {
		p.products(dst, q)
	}
	if m.cfg.kernel == SVMKernelRBF {
		// Match fillColumn's band boundaries. SIMD exponentials and
		// scalar tails can round differently, changing the SMO trajectory.
		workers := max(1, svcBandWorkers(len(dst), p.x.Cols, classicBandGrain))
		chunk := (len(dst) + workers - 1) / workers
		for lo := 0; lo < len(dst); lo += chunk {
			band := dst[lo:min(lo+chunk, len(dst))]
			simd.ExpScaledF64(band, band, -m.gammaVal)
		}
	} else {
		m.transformKernels(dst)
	}
}

func (m *SVC) sparseQueries(out []float64, x [][]float64) {
	work := func(lo, hi int) {
		tmp := svcPanelBuffer(len(m.dualCoef))
		defer releaseSVCBuffer(tmp)
		var q csrRow
		for i := lo; i < hi; i++ {
			q.cols, q.vals = q.cols[:0], q.vals[:0]
			var scan olsRow
			scan.count = -1
			if len(x[i]) <= binaryMaxFeatures {
				scan.scan(x[i], 0)
			}
			if scan.count < 0 {
				if m.sv != nil {
					out[i] = m.decision(x[i])
					continue
				}
				for j, v := range x[i] {
					if v != 0 {
						q.cols = append(q.cols, j)
						q.vals = append(q.vals, v)
					}
				}
				out[i] = m.sparseScore(q, tmp)
				continue
			}
			for _, col := range scan.cols[:scan.count] {
				q.cols = append(q.cols, int(col))
				q.vals = append(q.vals, x[i][col])
			}
			out[i] = m.sparseScore(q, tmp)
		}
	}
	if len(x)*len(m.dualCoef) >= 16384 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(x), work)
	} else {
		work(0, len(x))
	}
}

func (m *SVC) sparseScore(q csrRow, tmp []float64) float64 {
	m.sparse.products(tmp, q)
	m.transformKernels(tmp)
	score := m.b
	for j, v := range tmp {
		score += m.dualCoef[j] * v
	}
	return score
}

// FitCSR trains a binary SVC with compressed sparse features. The
// solver retains only support rows. The default gamma uses population
// variance, counting implicit zeros as observations.
func (m *SVC) FitCSR(x CSR, y []float64) error {
	_, err := m.fitCSR(x, y)
	return err
}

func (m *SVC) fitCSR(x CSR, y []float64) (int, error) {
	if _, err := x.validate(); err != nil {
		return 0, err
	}
	if x.Cols > 0 && len(y) > 0 && len(x.RowPtr)-1 == len(y) && len(x.Values)/len(y) == x.Cols {
		rows := make([][]float64, len(y))
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.fit(rows, y)
	}
	return m.fitInput(nil, &x, y)
}

func csrGamma(x CSR) float64 {
	n := float64(len(x.RowPtr)-1) * float64(x.Cols)
	var mean, m2 float64
	for _, v := range x.Values {
		mean += v
	}
	mean /= n
	// Account for implicit zero entries without expanding very wide rows.
	m2 = (n - float64(len(x.Values))) * mean * mean
	for _, v := range x.Values {
		d := v - mean
		m2 += d * d
	}
	if m2 == 0 {
		return 1 / float64(x.Cols)
	}
	return 1 / (float64(x.Cols) * (m2 / n))
}

func csrSupports(x CSR, alpha []float64, count int) *CSR {
	n := 0
	for i, a := range alpha {
		if a > 0 {
			n += x.RowPtr[i+1] - x.RowPtr[i]
		}
	}
	sv := &CSR{Cols: x.Cols, RowPtr: make([]int, 1, count+1), ColInd: make([]int, 0, n), Values: make([]float64, 0, n)}
	for i, a := range alpha {
		if a > 0 {
			row := x.row(i)
			sv.ColInd = append(sv.ColInd, row.cols...)
			sv.Values = append(sv.Values, row.vals...)
			sv.RowPtr = append(sv.RowPtr, len(sv.Values))
		}
	}
	return sv
}

// DecisionFunctionCSR returns signed scores for compressed sparse queries.
// Models trained on either input format are accepted.
func (m *SVC) DecisionFunctionCSR(x CSR) ([]float64, error) {
	return m.scoreCSR(x, false)
}

// PredictCSR predicts class labels for compressed sparse queries.
func (m *SVC) PredictCSR(x CSR) ([]float64, error) {
	return m.scoreCSR(x, true)
}

// EvaluateCSRInto computes [SVC.DecisionFunctionCSR] and [SVC.PredictCSR]
// in one pass. Each non-nil destination needs one entry per row.
// The same disjointness and validation rules as [SVC.EvaluateInto] apply.
func (m *SVC) EvaluateCSRInto(scores, labels []float64, x CSR) error {
	if err := m.validateCSRQueries(x); err != nil {
		return err
	}
	if err := checkSVCOutputs(scores, labels, len(x.RowPtr)-1); err != nil {
		return err
	}
	if scores != nil {
		m.scoreCSRInto(scores, x, false)
		if labels != nil {
			m.labelsFromScores(labels, scores)
		}
	} else if labels != nil {
		m.scoreCSRInto(labels, x, true)
	}
	return nil
}

func (m *SVC) validateCSRQueries(x CSR) error {
	if !m.fitted || x.Cols != m.nFeat {
		return fmt.Errorf("classic: SVC needs a fitted model and matching CSR width")
	}
	_, err := x.validate()
	return err
}

func (m *SVC) scoreCSR(x CSR, labels bool) ([]float64, error) {
	if err := m.validateCSRQueries(x); err != nil {
		return nil, err
	}
	out := make([]float64, len(x.RowPtr)-1)
	m.scoreCSRInto(out, x, labels)
	return out, nil
}

func (m *SVC) scoreCSRInto(out []float64, x CSR, labels bool) {
	n := len(out)
	if n == 0 {
		return
	}
	if x.Cols > 0 && len(x.Values)/n == x.Cols {
		view := x.fullView()
		defer view.release()
		m.scoreDenseInto(out, view.rows, labels)
		return
	}
	if labels && m.linear != nil {
		p := m.linear
		var tmp, row []float64
		for i := range out {
			q := x.row(i)
			score, norm := m.b, 0.
			for j, c := range q.cols {
				score += p.w[c] * q.vals[j]
				norm += math.Abs(q.vals[j])
			}
			if !(norm <= svcLinearLimit && math.Abs(score) > p.biasError+p.weightError*norm) {
				if m.sparse != nil {
					if tmp == nil {
						tmp = svcPanelBuffer(len(m.dualCoef))
						defer releaseSVCBuffer(tmp)
					}
					score = m.sparseScore(q, tmp)
				} else {
					if row == nil {
						row = make([]float64, x.Cols)
					}
					score = m.denseQueryScore(q, row)
				}
			}
			out[i] = score
		}
		m.scoreLabels(out)
		return
	}
	if n*len(m.dualCoef) >= 16384 && runtime.GOMAXPROCS(0) > 1 {
		m.scoreCSRParallel(out, x)
	} else {
		m.scoreCSRRange(out, x, 0, n)
	}
	if labels {
		m.scoreLabels(out)
	}
}

// Keep the captured CSR header out of the serial path.
func (m *SVC) scoreCSRParallel(out []float64, x CSR) {
	parallel.Rows(len(out), func(lo, hi int) { m.scoreCSRRange(out, x, lo, hi) })
}

func (m *SVC) scoreCSRRange(out []float64, x CSR, lo, hi int) {
	if m.sparse == nil {
		row := svcPanelBuffer(x.Cols)
		defer releaseSVCBuffer(row)
		clear(row)
		for i := lo; i < hi; i++ {
			out[i] = m.denseQueryScore(x.row(i), row)
		}
		return
	}
	// Most batches need only a short list of kernel products. Larger
	// models borrow a single buffer for the entire worker range.
	var local [1024]float64
	var tmp []float64
	if n := len(m.dualCoef); n <= len(local) {
		tmp = local[:n]
	} else {
		pooled := svcPanelBuffer(n)
		defer releaseSVCBuffer(pooled)
		tmp = pooled
	}
	for i := lo; i < hi; i++ {
		out[i] = m.sparseScore(x.row(i), tmp)
	}
}

func (m *SVC) denseQueryScore(q csrRow, row []float64) float64 {
	for j, c := range q.cols {
		row[c] = q.vals[j]
	}
	v := m.decision(row)
	for _, c := range q.cols {
		row[c] = 0
	}
	return v
}

// No distance cutoff is needed for a kernel column. Once one stream
// ends the remaining coordinates are differences against zero.
func svcMergeDistance(x, y csrRow) float64 {
	a, b := 0, 0
	var sum float64
	for a < len(x.cols) && b < len(y.cols) {
		i, j := x.cols[a], y.cols[b]
		v, w := math.Float64bits(x.vals[a]), math.Float64bits(y.vals[b])
		// Columns are nonnegative, so subtraction cannot overflow.
		// A negative difference leaves the larger key in place and
		// supplies zero for its value. Equal keys advance both cursors.
		skipA := int64(j-i) >> 63
		skipB := int64(i-j) >> 63
		a += 1 + int(skipA)
		b += 1 + int(skipB)
		v &^= uint64(skipA)
		w &^= uint64(skipB)
		delta := math.Float64frombits(v) - math.Float64frombits(w)
		sum += delta * delta
	}
	for _, v := range x.vals[a:] {
		sum += v * v
	}
	for _, v := range y.vals[b:] {
		sum += v * v
	}
	return sum
}
