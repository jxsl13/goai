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
	if m.cfg.kernel != SVMKernelLinear || len(m.sv) < 4 || len(m.sv) > 1<<30 || m.nFeat > 1<<30 || !(math.Abs(m.b) <= svcLinearLimit) {
		return nil
	}
	w := make([]float64, m.nFeat)
	var magnitude float64
	for i, row := range m.sv {
		a := m.dualCoef[i]
		if !(math.Abs(a) <= svcLinearLimit) {
			return nil
		}
		var peak float64
		for j, v := range row {
			peak = max(peak, math.Abs(v))
			w[j] += a * v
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
	eps := 16 * 0x1p-52 * (float64(len(m.sv)) + float64(m.nFeat) + 2)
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

func (m *SVC) scores(x [][]float64, labels bool) ([]float64, error) {
	if !m.fitted {
		return nil, fmt.Errorf("classic: svc DecisionFunction before Fit")
	}
	for i, row := range x {
		if len(row) != m.nFeat {
			return nil, fmt.Errorf("classic: SVC.DecisionFunction row %d width %d, want %d", i, len(row), m.nFeat)
		}
	}
	out := make([]float64, len(x))
	linear := labels && m.linear != nil
	poly := labels && m.poly != nil
	// Keep complete groups of eight together, even across workers.
	groups := (len(x) + 7) / 8
	workers := min(runtime.GOMAXPROCS(0), groups)
	if linear {
		workers = min(workers, len(x)*m.nFeat/(1<<16))
	} else if poly {
		workers = min(workers, len(x)*len(m.poly.coeff)/4096)
	} else {
		workers = min(workers, len(x)*len(m.sv)*m.nFeat/8192)
	}
	if workers <= 1 {
		m.scoreRows(out, x, labels)
	} else {
		parallel.Rows(workers, func(lo, hi int) {
			start, end := (lo*groups/workers)*8, min(len(x), (hi*groups/workers)*8)
			m.scoreRows(out[start:end], x[start:end], labels)
		})
	}
	return out, nil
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
	case len(x) < 4:
		for i, row := range x {
			out[i] = m.scoreOne(row)
		}
	default:
		m.scoreBatch(out, x)
	}
	if labels {
		for i, v := range out {
			label := m.classNeg
			if v >= 0 {
				label = m.classPos
			}
			out[i] = label
		}
	}
}

// With only a few queries, batch over supports instead of queries.
func (m *SVC) scoreOne(row []float64) float64 {
	var tmp [64]float64
	score := m.b
	for i := 0; i < len(m.sv); i += len(tmp) {
		end := min(i+len(tmp), len(m.sv))
		v := tmp[:end-i]
		m.kernelBand(v, row, m.sv[i:end], nil)
		for j, value := range v {
			score += m.dualCoef[i+j] * value
		}
	}
	return score
}

func (m *SVC) kernelBand(values, sv []float64, rows [][]float64, packed []float64) {
	svcProducts(values, sv, rows, packed, 0, m.cfg.kernel == SVMKernelRBF)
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

// Reuse each support across a block of queries. Each score is updated
// in the original support order and each dot product in feature order.
func (m *SVC) scoreBatch(out []float64, x [][]float64) {
	const block = 32
	var scratch [block * 128]float64
	var buf [block]float64
	for len(x) > 0 {
		n := min(len(x), block)
		if n < 4 {
			for i, row := range x {
				out[i] = m.scoreOne(row)
			}
			return
		}
		rows, scores, values := x[:n], out[:n], buf[:n]
		var packed []float64
		if svcVectorRows && m.nFeat <= 128 && n >= 8 && len(m.sv) >= 8 {
			packed = scratch[:n/8*8*m.nFeat]
			svcPack(packed, rows, m.nFeat)
		}
		for i := range scores {
			scores[i] = m.b
		}
		for i, sv := range m.sv {
			m.kernelBand(values, sv, rows, packed)
			a := m.dualCoef[i]
			for j, v := range values {
				scores[j] += a * v
			}
		}
		x, out = x[n:], out[n:]
	}
}
