package classic

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// For a linear kernel, w = Σ dualCoef[i]*sv[i]. The two evaluation
// orders can round differently. Predict only uses w when both signs
// must agree. DecisionFunction retains the ordered support expansion.
type svcLinearPredictor struct {
	w                      []float64
	biasError, weightError float64
}

// Bound the input magnitudes so neither evaluation order can overflow,
// including the original dot products before coefficient scaling.
const svcLinearLimit = 0x1p300

func (m *SVC) prepareLinearPredictor() *svcLinearPredictor {
	if m.cfg.kernel != SVMKernelLinear || len(m.dualCoef) < 4 || len(m.dualCoef) > 1<<30 || m.nFeat > 1<<30 || !(math.Abs(m.b) <= svcLinearLimit) {
		return nil
	}
	if m.sv == nil && m.nFeat > 1<<20 {
		return nil
	}
	w := make([]float64, m.nFeat)
	var magnitude float64
	for i, a := range m.dualCoef {
		if !(math.Abs(a) <= svcLinearLimit) {
			return nil
		}
		var peak float64
		if m.sv == nil {
			row := m.sparse.x.row(i)
			for j, c := range row.cols {
				v := row.vals[j]
				peak = max(peak, math.Abs(v))
				w[c] += a * v
			}
		} else {
			for j, v := range m.sv[i] {
				peak = max(peak, math.Abs(v))
				w[j] += a * v
			}
		}
		if !(peak <= svcLinearLimit) {
			return nil
		}
		magnitude += math.Abs(a) * peak
	}
	// Each summand goes through at most nSV+d+2 rounded operations
	// in either order. The sum of absolute contributions is at most
	// |b| + magnitude*||query||₁. Allow slack for both orders and for
	// rounding the bound itself. Even 2^60 underflows, each amplified
	// by 2^300, contribute less than 2^-600 in absolute error.
	eps := 16 * 0x1p-52 * (float64(len(m.dualCoef)) + float64(m.nFeat) + 2)
	return &svcLinearPredictor{w: w, biasError: math.Abs(m.b)*eps + 0x1p-600, weightError: magnitude * eps}
}

func (m *SVC) predictLinear(out []float64, x [][]float64) {
	p := m.linear
	i := 0
	if svcVectorRows && len(p.w) >= 8 {
		for i < len(x) {
			i += m.linearPrefix(out[i:], x[i:])
			if i == len(x) {
				return
			}
			label := m.classNeg
			if m.decision(x[i]) >= 0 {
				label = m.classPos
			}
			out[i] = label
			i++
		}
		return
	}
	for i, row := range x {
		score, norm := m.b, 0.0
		for j, v := range row {
			score += p.w[j] * v
			norm += math.Abs(v)
		}
		if !(norm <= svcLinearLimit && math.Abs(score) > p.biasError+p.weightError*norm) {
			score = m.decision(row)
		}
		label := m.classNeg
		if score >= 0 {
			label = m.classPos
		}
		out[i] = label
	}
}

// EvaluateInto computes [SVC.DecisionFunction] and [SVC.Predict] for
// the same rows. Pass nil for either unwanted output. Each non-nil
// destination must have len(x) entries and be disjoint from the other
// destination and the input. Validation errors leave both unchanged.
// With both outputs requested, labels come from the signed scores.
// Requesting only labels retains the linear and polynomial shortcuts.
func (m *SVC) EvaluateInto(scores, labels []float64, x [][]float64) error {
	if err := m.validateQueries(x); err != nil {
		return err
	}
	if err := checkSVCOutputs(scores, labels, len(x)); err != nil {
		return err
	}
	if scores != nil {
		m.scoreDenseInto(scores, x, false)
		if labels != nil {
			m.labelsFromScores(labels, scores)
		}
	} else if labels != nil {
		m.scoreDenseInto(labels, x, true)
	}
	return nil
}

func checkSVCOutputs(scores, labels []float64, n int) error {
	if scores != nil && len(scores) != n {
		return fmt.Errorf("classic: SVC scores length %d, want %d", len(scores), n)
	}
	if labels != nil && len(labels) != n {
		return fmt.Errorf("classic: SVC labels length %d, want %d", len(labels), n)
	}
	return nil
}

func (m *SVC) validateQueries(x [][]float64) error {
	if !m.fitted {
		return fmt.Errorf("classic: svc DecisionFunction before Fit")
	}
	for i, row := range x {
		if m.sparse != nil && m.sv == nil && !finiteQuery(row) {
			return fmt.Errorf("classic: nonfinite query at row %d", i)
		}
		if len(row) != m.nFeat {
			return fmt.Errorf("classic: SVC.DecisionFunction row %d width %d, want %d", i, len(row), m.nFeat)
		}
	}
	return nil
}

func (m *SVC) scores(x [][]float64, labels bool) ([]float64, error) {
	if err := m.validateQueries(x); err != nil {
		return nil, err
	}
	out := make([]float64, len(x))
	m.scoreDenseInto(out, x, labels)
	return out, nil
}

func (m *SVC) scoreDenseInto(out []float64, x [][]float64, labels bool) {
	if len(m.sv) >= 8 && !(labels && m.linear != nil) {
		if b := compactQueries(x); b != nil {
			m.scoreQueries(out[:len(b.rows)], b.rows, labels)
			expandPredictions(b, out)
			return
		}
	}
	m.scoreQueries(out, x, labels)
}

func (m *SVC) scoreQueries(out []float64, x [][]float64, labels bool) {
	linear := labels && m.linear != nil
	poly := labels && m.poly != nil
	if !linear && m.sparse != nil {
		m.sparseQueries(out, x)
		if labels {
			m.scoreLabels(out)
		}
		return
	}
	// Keep complete groups of eight together, even across workers.
	groups := (len(x) + 7) / 8
	workers := min(runtime.GOMAXPROCS(0), groups)
	if linear {
		workers = min(workers, len(x)*m.nFeat/(1<<16))
	} else if poly {
		workers = min(workers, len(x)*len(m.poly.coeff)/4096)
	} else {
		workPerWorker := 8192
		if m.useQueryPanels() {
			workPerWorker = 32768
		}
		workers = min(workers, len(x)*len(m.sv)*m.nFeat/workPerWorker)
	}
	if len(x) > 0 && len(x) <= 16 && !linear && !poly && m.binary == nil && !m.forceScalarRBF && m.parallelShort(out, x) {
		if labels {
			m.scoreLabels(out)
		}
		return
	}
	if workers <= 1 {
		m.scoreRows(out, x, labels)
	} else {
		parallel.Rows(workers, func(lo, hi int) {
			start, end := (lo*groups/workers)*8, min(len(x), (hi*groups/workers)*8)
			m.scoreRows(out[start:end], x[start:end], labels)
		})
	}
}

func (m *SVC) scoreRows(out []float64, x [][]float64, labels bool) {
	switch {
	case labels && m.linear != nil:
		m.predictLinear(out, x)
		return
	case labels && m.poly != nil:
		for i, row := range x {
			out[i] = m.polynomialSign(row)
		}
	case m.forceScalarRBF || len(m.sv) < 4:
		for i, row := range x {
			out[i] = m.decision(row)
		}
	case m.binary != nil:
		m.scoreBinary(out, x)
	case len(x) < 4:
		for i, row := range x {
			out[i] = m.scoreOne(row)
		}
	default:
		m.scoreBatch(out, x)
	}
	if labels {
		m.scoreLabels(out)
	}
}

func (m *SVC) scoreLabels(out []float64) {
	m.labelsFromScores(out, out)
}

func (m *SVC) labelsFromScores(out, scores []float64) {
	for i, v := range scores {
		label := m.classNeg
		if v >= 0 {
			label = m.classPos
		}
		out[i] = label
	}
}

// With only a few queries, batch over supports instead of queries.
func (m *SVC) scoreOne(row []float64) float64 {
	var tmp [64]float64
	score := m.b
	for i := 0; i < len(m.sv); i += len(tmp) {
		end := min(i+len(tmp), len(m.sv))
		v := tmp[:end-i]
		rows := m.sv[i:end]
		rbf := m.cfg.kernel == SVMKernelRBF
		n := len(v) &^ 7
		if len(m.short) > 0 && n > 0 {
			svcPanelKernel(v[:n], row, m.short[i*m.nFeat:], rbf)
		} else {
			n = svcSupportProducts(v, row, rows, rbf)
		}
		if n < len(v) {
			svcPlainProducts(v[n:], row, rows[n:], rbf)
		}
		m.transformKernels(v)
		for j, value := range v {
			score += m.dualCoef[i+j] * value
		}
	}
	return score
}

func (m *SVC) kernelBand(values, sv []float64, rows [][]float64, packed []float64) {
	svcProducts(values, sv, rows, packed, 0, m.cfg.kernel == SVMKernelRBF)
	m.transformKernels(values)
}

func (m *SVC) transformKernels(values []float64) {
	switch m.cfg.kernel {
	case SVMKernelRBF:
		if !simd.TryExpScaledF64Exact(values, values, -m.gammaVal) {
			for j, v := range values {
				values[j] = math.Exp(-m.gammaVal * v)
			}
		}
	case SVMKernelPoly:
		for j, v := range values {
			values[j] = svcPolynomialPower(m.gammaVal*v+m.cfg.coef0, m.cfg.degree)
		}
	}
}

const (
	svcQueryBlock    = 32
	svcMaxQueryWidth = svcMaxPoolElements / 8
)

func (m *SVC) useQueryPanels() bool {
	return svcVectorRows && m.nFeat <= svcMaxQueryWidth && len(m.sv) >= 8
}

// Reuse each support across a block of queries. Each score is updated
// in the original support order and each dot product in feature order.
func (m *SVC) scoreBatch(out []float64, x [][]float64) {
	if m.useQueryPanels() {
		// Reduce the row count before moving wide panels off the stack.
		// Each worker holds at most one pooled panel of eight rows.
		if m.nFeat > 1024 {
			scratch := svcPanelBuffer(8 * m.nFeat)
			m.scoreBlocks(out, x, scratch)
			releaseSVCBuffer(scratch)
		} else if m.nFeat > 128 {
			var scratch [8 * 1024]float64
			m.scoreBlocks(out, x, scratch[:])
		} else {
			var scratch [svcQueryBlock * 128]float64
			m.scoreBlocks(out, x, scratch[:])
		}
		return
	}
	m.scoreBlocks(out, x, nil)
}

func (m *SVC) scoreBlocks(out []float64, x [][]float64, scratch []float64) {
	block := svcQueryBlock
	if len(scratch) > 0 {
		block = min(block, (len(scratch)/m.nFeat)&^7)
	}
	var buf [svcQueryBlock]float64
	for len(x) > 0 {
		n := min(len(x), block)
		if n < 4 {
			for i, row := range x {
				out[i] = m.scoreOne(row)
			}
			return
		}
		rows, scores := x[:n], out[:n]
		var padded [svcQueryBlock][]float64
		var tmp [svcQueryBlock]float64
		var packed []float64
		if len(scratch) > 0 {
			// Fill a partial panel with copies of a valid query. Each
			// lane is independent and only real scores are copied back.
			if n%8 != 0 {
				count := (n + 7) &^ 7
				copy(padded[:], rows)
				for j := n; j < count; j++ {
					padded[j] = rows[n-1]
				}
				rows = padded[:count]
				scores = tmp[:count]
			}
			packed = scratch[:len(rows)*m.nFeat]
			svcPack(packed, rows, m.nFeat)
		}
		for i := range scores {
			scores[i] = m.b
		}
		first := 0
		if len(packed) > 0 {
			first = m.scorePanels(scores, packed)
		}
		values := buf[:len(rows)]
		for i := first; i < len(m.sv); i++ {
			m.kernelBand(values, m.sv[i], rows, packed)
			a := m.dualCoef[i]
			for j, v := range values {
				scores[j] += a * v
			}
		}
		if len(rows) != n {
			copy(out, scores[:n])
		}
		x, out = x[n:], out[n:]
	}
}

// Small batches offer few independent query panels. Compute kernel
// values over disjoint support ranges and accumulate in support order.
func (m *SVC) parallelShort(out []float64, x [][]float64) bool {
	n := len(m.sv)
	groups := n / 8
	workers := min(runtime.GOMAXPROCS(0), groups, n*m.nFeat*len(x)/(1<<16))
	if workers < 4 || n*len(x) > svcMaxPoolElements || n*m.nFeat < 1<<17 || m.nFeat < 8 {
		return false
	}

	if svcVectorRows && len(x) >= 8 {
		return m.parallelTiles(out, x, workers)
	}
	packed := m.short
	vals := svcPanelBuffer(n * len(x))
	parallel.Rows(workers, func(lo, hi int) {
		first, stop := lo*groups*len(x)/workers, hi*groups*len(x)/workers
		for first < stop {
			i := first / groups
			start := (first % groups) * 8
			last := min(stop, (i+1)*groups)
			end := (last - i*groups) * 8
			v := vals[i*n:][:n]
			if packed != nil {
				svcPanelKernel(v[start:end], x[i], packed[start*m.nFeat:], m.cfg.kernel == SVMKernelRBF)
			} else if svcVectorRows {
				svcSupportProducts(v[start:end], x[i], m.sv[start:end], m.cfg.kernel == SVMKernelRBF)
			} else {
				svcPlainProducts(v[start:end], x[i], m.sv[start:end], m.cfg.kernel == SVMKernelRBF)
			}
			if end == groups*8 {
				svcPlainProducts(v[end:], x[i], m.sv[end:], m.cfg.kernel == SVMKernelRBF)
				end = n
			}
			m.transformKernels(v[start:end])
			first = last
		}
	})
	for i := range x {
		score := m.b
		for j, v := range vals[i*n:][:n] {
			score += m.dualCoef[j] * v
		}
		out[i] = score
	}
	releaseSVCBuffer(vals)
	return true
}
