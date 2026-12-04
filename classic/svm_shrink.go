package classic

import (
	"math"
	"math/bits"
)

// A bound row that is currently ineligible to improve the objective with
// any opposite-set member can temporarily leave the working set. A free
// coefficient belongs to both sets and stays eligible.
func shrinkSMOBlocks(sets []svcSMOBlock, errors []float64, upMin, lowMax float64) int {
	removed := 0
	for k, block := range sets {
		for mask := block.up &^ block.low; mask != 0; mask &= mask - 1 {
			if errors[k*64+bits.TrailingZeros64(mask)] > lowMax {
				sets[k].up &^= mask & -mask
				removed++
			}
		}
		for mask := block.low &^ block.up; mask != 0; mask &= mask - 1 {
			if errors[k*64+bits.TrailingZeros64(mask)] < upMin {
				sets[k].low &^= mask & -mask
				removed++
			}
		}
	}
	return removed
}

func svcActiveRows(dst []int, sets []svcSMOBlock) []int {
	dst = dst[:0]
	for k, block := range sets {
		for mask := block.up | block.low; mask != 0; mask &= mask - 1 {
			dst = append(dst, k*64+bits.TrailingZeros64(mask))
		}
	}
	return dst
}

// Reconstruct the skipped errors from the full dual before testing the
// global gap or computing the intercept, including at the iteration limit.
func restoreSMOErrors(kc *kernelCache, sets []svcSMOBlock, alpha, y, errors []float64) {
	var inactive []int
	for i := range alpha {
		b := sets[i/64]
		if (b.up|b.low)&(uint64(1)<<uint(i%64)) == 0 {
			errors[i] = -y[i]
			inactive = append(inactive, i)
		}
	}
	for i, a := range alpha {
		if a == 0 {
			continue
		}
		col := kc.column(i)
		coef := a * y[i]
		for _, t := range inactive {
			errors[t] += coef * col[t]
		}
	}
}

// svcWorkingSetExtrema chooses the last minimum in I_up. Only the
// value of the I_low maximum is needed for the stopping test.
func svcWorkingSetExtrema(sets []svcSMOBlock, e []float64) (iUp int, eUpMin, eLowMax float64) {
	iUp = -1
	eUpMin = math.Inf(1)
	eLowMax = math.Inf(-1)
	for block, set := range sets {
		for mask := set.up; mask != 0; mask &= mask - 1 {
			t := block*64 + bits.TrailingZeros64(mask)
			if e[t] <= eUpMin {
				eUpMin, iUp = e[t], t
			}
		}
		for mask := set.low; mask != 0; mask &= mask - 1 {
			t := block*64 + bits.TrailingZeros64(mask)
			if e[t] > eLowMax {
				eLowMax = e[t]
			}
		}
	}

	return
}

// svcWorkingPartner ranks positive-gradient pairs by their predicted
// objective decrease, retaining the last index on ties.
func svcWorkingPartner(sets []svcSMOBlock, e, diag, Ki []float64, Kii, eUpMin float64) (jLow int, curvature float64) {
	const tau = 1e-12
	jLow = -1
	objMin := math.Inf(1)
	for block, set := range sets {
		for mask := set.low; mask != 0; mask &= mask - 1 {
			t := block*64 + bits.TrailingZeros64(mask)
			gradDiff := e[t] - eUpMin
			if gradDiff > 0 {
				eta := Kii + diag[t] - 2*Ki[t]
				if eta <= 0 {
					eta = tau
				}
				obj := -(gradDiff * gradDiff) / eta
				if obj <= objMin {
					objMin = obj
					jLow = t
					curvature = eta
				}
			}
		}
	}

	return
}

func resetSMOBlocks(sets []svcSMOBlock, alpha, y []float64, C float64) {
	for i, a := range alpha {
		sets[i/64].set(i, svcSMOStatus(y[i], a, C))
	}
}
