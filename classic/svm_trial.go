package classic

import "math"

// A trial solves over free dual coefficients in a separate workspace.
// Only a model satisfying the KKT conditions on all training rows can
// replace the feasible SMO state.
type svcDualTrial struct {
	alpha, errors []float64
	free          []int
	gram          [][]float64
	direction     []float64
	cols          [][]float64
}

func (s *svcDualTrial) finish(kc *kernelCache, alpha, errors, y []float64, fullGradient bool, budget int) (float64, int, bool) {
	C, tol := kc.m.cfg.c, kc.m.cfg.tol
	// Allow a few dependent rows while moving coefficients to their bounds.
	// Keep the cubic-time factorization small even on wide inputs.
	limit := min(len(kc.x[0])+6, 128)
	fixedBounds := kc.smallRBF != nil
	if fixedBounds {
		limit = min(kc.n, 64)
	}
	// Each trial iteration can introduce two new kernel columns. A trial
	// must leave every cached column available if the pair solver resumes.
	if kc.cap < kc.n {
		budget = min(budget, (kc.cap-len(kc.order))/2)
	}
	if budget <= 0 {
		return 0, 0, false
	}
	free := 0
	for _, a := range alpha {
		if a > 0 && a < C {
			free++
			if free > limit {
				return 0, 0, false
			}
		}
	}
	if free < 2 {
		return 0, 0, false
	}
	if s.alpha == nil {
		s.alpha = make([]float64, len(y))
		s.errors = make([]float64, len(y))
		s.free = make([]int, 0, limit+2)
	}
	if fixedBounds {
		limit = free
	} // This trial can only lose free rows.
	if len(s.direction) < limit {
		s.direction = make([]float64, limit)
		s.cols = make([][]float64, limit)
		s.gram = make([][]float64, limit-1)
		data := make([]float64, (limit-1)*(limit-1))
		for i := range s.gram {
			s.gram[i] = data[i*(limit-1) : (i+1)*(limit-1)]
		}
	}
	defer clear(s.cols) // A failed trial must release references before FIFO eviction resumes.
	copy(s.alpha, alpha)
	if fixedBounds {
		// Shrinking always keeps free-row errors current.
		copy(s.errors, errors)
		return s.finishOnFace(kc, y, C, tol, budget)
	}
	if fullGradient {
		copy(s.errors, errors)
	} else {
		s.expand(kc, y, 0)
	}
	for moves := range budget {
		up, low, gap := s.extrema(y, C)
		if gap < tol {
			rho, ok := s.certify(kc, y)
			return rho, moves, ok
		}
		if len(s.free) > limit || up < 0 || low < 0 {
			return 0, moves, false
		}
		if s.freeStep(kc, y, C, tol) {
			continue
		}
		// Move the maximal violating pair to admit a coefficient at a bound.
		ki, kj := kc.column(up), kc.column(low)
		eta := max(kc.diag[up]+kc.diag[low]-2*ki[low], 1e-12)
		a, b, _ := svcPairStep(s.alpha[up], s.alpha[low], y[up], y[low], C, gap/eta)
		if a == s.alpha[up] && b == s.alpha[low] {
			return 0, moves, false
		}
		s.update(up, a, y[up], ki)
		s.update(low, b, y[low], kj)
	}
	return 0, budget, false
}

// finishOnFace keeps bound coefficients fixed. Its incremental updates
// need only touch the remaining free rows. The final check uses all rows.
func (s *svcDualTrial) finishOnFace(kc *kernelCache, y []float64, C, tol float64, budget int) (float64, int, bool) {
	s.free = s.free[:0]
	for i, a := range s.alpha {
		if a > 0 && a < C {
			s.free = append(s.free, i)
		}
	}
	for moves := range budget {
		if !s.freeStep(kc, y, C, tol) {
			rho, ok := s.certify(kc, y)
			return rho, moves, ok
		}
		retained := s.free[:0]
		for _, i := range s.free {
			if a := s.alpha[i]; a > 0 && a < C {
				retained = append(retained, i)
			}
		}
		s.free = retained
	}
	return 0, budget, false
}

func (s *svcDualTrial) extrema(y []float64, C float64) (up, low int, gap float64) {
	up, low = -1, -1
	lo, hi := math.Inf(1), math.Inf(-1)
	s.free = s.free[:0]
	for i, a := range s.alpha {
		status := svcSMOStatus(y[i], a, C)
		v := s.errors[i]
		if status&svcSMOIUp != 0 && v <= lo {
			lo, up = v, i
		}
		if status&svcSMOILow != 0 && v >= hi {
			hi, low = v, i
		}
		if a > 0 && a < C {
			s.free = append(s.free, i)
		}
	}
	return up, low, hi - lo
}

func (s *svcDualTrial) update(i int, a, y float64, col []float64) {
	change := y * (a - s.alpha[i])
	s.alpha[i] = a
	svcAddColumn(s.errors, col, change)
}

// Eliminate one coefficient using the equality constraint. For each of the
// others the coordinate direction is x_i - x_ref. A small ridge permits a
// trial step on a singular face. Acceptance uses the original kernel and objective constraints.
func (s *svcDualTrial) freeStep(kc *kernelCache, y []float64, C, tol float64) bool {
	k := len(s.free) - 1
	if k < 1 {
		return false
	}
	ref := s.free[k]
	lo, hi := s.errors[ref], s.errors[ref]
	for _, i := range s.free[:k] {
		lo = min(lo, s.errors[i])
		hi = max(hi, s.errors[i])
	}
	if !(hi-lo > tol/4) {
		return false
	}
	// Keep every selected column alive through the solve, even if a
	// later fetch evicts one from the FIFO.
	kc.hold = true
	for j, i := range s.free {
		s.cols[j] = kc.column(i)
	}
	kc.hold = false
	refCol := s.cols[k]
	var largest float64
	for j, i := range s.free[:k] {
		col := s.cols[j]
		for h, t := range s.free[:j+1] {
			s.gram[j][h] = (col[t] - col[ref]) - (refCol[t] - refCol[ref])
		}
		largest = max(largest, s.gram[j][j])
		s.direction[j] = s.errors[ref] - s.errors[i]
	}
	ridge := max(1e-14, largest*1e-9)
	for j := range k {
		s.gram[j][j] += ridge
	}
	gram, direction := s.gram[:k], s.direction[:k]
	if cholSolveTo(gram, direction, gram, direction) != nil {
		return false
	}
	var sum float64
	for _, v := range s.direction[:k] {
		sum += v
	}
	s.direction[k] = -sum

	scale, bound := 1.0, 0.0
	hit := -1
	for j, i := range s.free {
		delta := s.direction[j] * y[i]
		if delta == 0 {
			continue
		}
		target := 0.0
		if delta > 0 {
			target = C
		}
		if room := (target - s.alpha[i]) / delta; room <= scale {
			scale, hit, bound = room, i, target
		}
	}
	if !(scale > 0) {
		return false
	}
	for j, i := range s.free {
		a := max(0, min(C, s.alpha[i]+scale*s.direction[j]*y[i]))
		if i == hit {
			a = bound
		}
		if kc.smallRBF != nil {
			change := y[i] * (a - s.alpha[i])
			s.alpha[i] = a
			col := s.cols[j]
			for _, t := range s.free {
				s.errors[t] += change * col[t]
			}
		} else {
			s.update(i, a, y[i], s.cols[j])
		}
	}
	return true
}

// expand starts each row at the intercept and adds supports in prediction
// order. Subtracting the label produces the error used by the KKT test.
func (s *svcDualTrial) expand(kc *kernelCache, y []float64, intercept float64) {
	for i := range s.errors {
		s.errors[i] = intercept
	}
	for i, a := range s.alpha {
		if a != 0 {
			coef := a * y[i]
			svcAddColumn(s.errors, kc.column(i), coef)
		}
	}
	for i, v := range y {
		s.errors[i] -= v
	}
}

func (s *svcDualTrial) certify(kc *kernelCache, y []float64) (float64, bool) {
	C, tol := kc.m.cfg.c, kc.m.cfg.tol
	var balance float64
	for i, a := range s.alpha {
		if !(a >= 0 && a <= C) {
			return 0, false
		}
		balance += a * y[i]
	}
	if !(math.Abs(balance) <= 1e-12*C) {
		return 0, false
	}
	if kc.smallRBF == nil || len(s.free) == 0 {
		s.expand(kc, y, 0)
	}
	rho := kc.m.calcRho(s.alpha, s.errors, y, len(y))
	s.expand(kc, y, -rho)
	lo, hi := math.Inf(1), math.Inf(-1)
	for i, a := range s.alpha {
		v := s.errors[i]
		marginError := v * y[i]
		if math.IsNaN(v) || math.IsInf(v, 0) || a < C && marginError < -tol || a > 0 && marginError > tol {
			return 0, false
		}
		status := svcSMOStatus(y[i], a, C)
		if status&svcSMOIUp != 0 {
			lo = min(lo, v)
		}
		if status&svcSMOILow != 0 {
			hi = max(hi, v)
		}
	}
	return rho, hi-lo < tol
}

func svcAddColumn(dst, col []float64, scale float64) {
	for i := svcGradientPrefix(dst, col, nil, scale, 0); i < len(dst); i++ {
		dst[i] += scale * col[i]
	}
}
