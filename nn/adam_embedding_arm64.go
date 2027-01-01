package nn

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/tensor"
)

// A zero-gradient update with two positive-zero moments must leave
// both moments at +0 and contribute +0 to the weight subtraction.
func adamCanSkip(p, g *tensor.Tensor, active []bool, r *adamF64Coefficients) bool {
	if !p.IsContiguous() || !g.IsContiguous() || optimizerStorageOverlaps(p, g) {
		return false
	}
	if !(r.beta1 >= 0 && r.beta1 < 1 && r.beta2 >= 0 && r.beta2 < 1 &&
		r.eps >= 0x1p-1022 && r.lr <= math.MaxFloat64 && !math.Signbit(r.lr) &&
		r.decay > 0 && r.decay <= math.MaxFloat64 && r.invCorrection1 > 0 && r.invCorrection1 <= math.MaxFloat64 &&
		r.invCorrection2 > 0 && r.invCorrection2 <= math.MaxFloat64) {
		return false
	}
	// Sampling only selects the algorithm. Never skip a block without
	// checking its entire current gradient and its update history.
	busy := 0
	for i := range 16 {
		k := i * len(active) / 16
		if active[k] || g.AtF64(tensor.Unravel(k*adamBlock, g.Shape())...) != 0 {
			busy++
		}
	}
	return busy < 8
}

//go:noescape
func adamPositiveZeros(src unsafe.Pointer, lines int) bool

func adamZeroGradient(g *tensor.Tensor, lo int) bool {
	switch g.Dtype() {
	case tensor.F32:
		return adamPositiveZeros(unsafe.Pointer(&flatF32(g)[lo]), adamBlock*4/64)
	case tensor.F64:
		return adamPositiveZeros(unsafe.Pointer(&flatF64(g)[lo]), adamBlock*8/64)
	default:
		return adamPositiveZeros(unsafe.Pointer(&flatHalf(g)[lo]), adamBlock*2/64)
	}
}

func adamDispatch(p, g *tensor.Tensor, active []bool, decay float64, update func(int, int)) {
	n := p.Numel()
	if active == nil {
		parStep(n, update)
		return
	}
	parStepRows(len(active), n, func(lo, hi int) {
		// Coalesce both kinds of run so dense regions retain the normal
		// vector kernel and cold regions amortize conversion and dispatch.
		first := lo * adamBlock
		cold := false
		for k := lo; k < hi; k++ {
			start := k * adamBlock
			skip := !active[k] && n-start >= adamBlock && adamZeroGradient(g, start)
			if !skip {
				active[k] = true
			}
			if skip != cold {
				if first < start {
					if cold {
						adamDecayRange(p, first, start, decay)
					} else {
						update(first, start)
					}
				}
				first, cold = start, skip
			}
		}
		end := min(hi*adamBlock, n)
		if cold {
			adamDecayRange(p, first, end, decay)
		} else {
			update(first, end)
		}
	})
}

func adamDecayRange(p *tensor.Tensor, start, end int, decay float64) {
	if f := flatF64(p); f != nil {
		scaleClippedGradients(f[start:end], f[start:end], decay)
		return
	}
	if f := flatF32(p); f != nil {
		scaleClippedGradients(f[start:end], f[start:end], decay)
		return
	}
	var buf [stepTile]float32
	for lo := start; lo < end; lo += stepTile {
		hi := min(end, lo+stepTile)
		x := loadStepTile(p, lo, hi, buf[:hi-lo])
		scaleClippedGradients(x, x, decay)
		storeStepTile(p, lo, hi, x)
	}
}
