package classic

import "math"

// For small feature counts, collect like monomials in the signed sum
// of degree-two or degree-three kernels. Index zero represents the
// constant coordinate. Coefficients use i <= j <= k, in loop order.
type svcPolynomialPredictor struct {
	coeff                  []float64
	degree                 int
	biasError, weightError float64
}

const svcPolyLimit = 0x1p60
const svcPolyFeatures = 16

func (m *SVC) preparePolynomialPredictor() *svcPolynomialPredictor {
	if m.cfg.kernel != SVMKernelPoly || m.nFeat > svcPolyFeatures || len(m.sv) > 1<<30 {
		return nil
	}
	degree := m.cfg.degree
	width := m.nFeat + 1
	terms := width * (width + 1) / 2
	if degree == 3 {
		terms = terms * (width + 2) / 3
	} else if degree != 2 {
		return nil
	}
	if len(m.sv)*m.nFeat < 8*terms || !(math.Abs(m.gammaVal) <= svcPolyLimit && math.Abs(m.cfg.coef0) <= svcPolyLimit && math.Abs(m.b) <= svcPolyLimit) {
		return nil
	}
	coeff := make([]float64, terms)
	var magnitude float64
	var v [svcPolyFeatures + 1]float64
	v[0] = m.cfg.coef0
	for t, row := range m.sv {
		a := m.dualCoef[t]
		if !(math.Abs(a) <= svcPolyLimit) {
			return nil
		}
		peak := math.Abs(v[0])
		for j, r := range row {
			if !(math.Abs(r) <= svcPolyLimit) {
				return nil
			}
			v[j+1] = m.gammaVal * r
			peak = max(peak, math.Abs(v[j+1]))
		}
		bound := peak * peak
		if degree == 3 {
			bound *= peak
		}
		magnitude += math.Abs(a) * bound
		dst := coeff
		for i := range width {
			ai := a * v[i]
			if degree == 2 {
				for j, value := range v[i:width] {
					dst[j] += ai * value
				}
				dst = dst[width-i:]
				continue
			}
			for j := i; j < width; j++ {
				aij := ai * v[j]
				for k, value := range v[j:width] {
					dst[k] += aij * value
				}
				dst = dst[width-j:]
			}
		}
	}
	// Count permutations once, outside the support loop.
	pos := 0
	for i := range width {
		for j := i; j < width; j++ {
			if degree == 2 {
				if i != j {
					coeff[pos] *= 2
				}
				pos++
				continue
			}
			for k := j; k < width; k++ {
				switch {
				case i == k:
					// All three indices are equal.
				case i == j || j == k:
					coeff[pos] *= 3
				default:
					coeff[pos] *= 6
				}
				pos++
			}
		}
	}
	// The absolute expansion is bounded by |b| + magnitude*(1+||x||₁)^degree.
	// Include both rounding paths, including dot products and evaluation of
	// the power. The magnitude caps keep even the cubic sum below 2^660;
	// the floor covers subnormal products before later multiplications.
	eps := 32 * 0x1p-52 * (float64(len(m.sv)) + float64(terms+width+16))
	return &svcPolynomialPredictor{coeff: coeff, degree: degree, biasError: math.Abs(m.b)*eps + 0x1p-320, weightError: magnitude * eps}
}

func (m *SVC) polynomialSign(row []float64) float64 {
	p := m.poly
	var q [svcPolyFeatures + 1]float64
	q[0] = 1
	norm := 1.0
	for i, v := range row {
		norm += math.Abs(v)
		q[i+1] = v
	}
	if !(norm <= svcPolyLimit) {
		return m.decision(row)
	}
	x := q[:len(row)+1]
	coeff := p.coeff
	score := m.b
	for i, v := range x {
		var outer float64
		if p.degree == 2 {
			outer = dot(x[i:], coeff)
			coeff = coeff[len(x)-i:]
		} else {
			for j := i; j < len(x); j++ {
				outer += x[j] * dot(x[j:], coeff)
				coeff = coeff[len(x)-j:]
			}
		}
		score += v * outer
	}
	bound := p.weightError * norm * norm
	if p.degree == 3 {
		bound *= norm
	}
	if math.Abs(score) > p.biasError+bound {
		return score
	}
	return m.decision(row)
}
