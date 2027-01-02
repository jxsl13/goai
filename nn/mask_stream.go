package nn

import (
	"encoding/binary"
	"math"
	"math/bits"
	"math/rand/v2"

	"github.com/jxsl13/goai/internal/parallel"
)

const maskBits = 1<<53 - 1

// rand/v2.Float64 divides the low 53 bits of one draw by 2^53.
// Comparing to the ceiling preserves the decision at exact boundaries.
func maskThreshold(rate float64) uint64 {
	if rate <= 0 {
		return 0
	}
	if !(rate < 1) {
		return 1 << 53
	}
	return uint64(math.Ceil(rate * (1 << 53)))
}

// Each worker starts at the same draw as a serial walk. Only the
// worker owning the final range publishes the source for the next call.
func maskRows(src *rand.PCG, n int, body func(*rand.PCG, int, int)) {
	if n < 1<<15 || parallel.Workers() == 1 {
		body(src, 0, n)
		return
	}
	initial, ok := readMaskState(src)
	if !ok {
		body(src, 0, n)
		return
	}
	parallel.Rows(n, func(lo, hi int) {
		start := maskJump(lo).apply(initial)
		r := rand.NewPCG(start.hi, start.lo)
		body(r, lo, hi)
		if hi == n {
			*src = *r
		}
	})
}

type maskState struct{ hi, lo uint64 }

// Compute a*b+c modulo 2^128, the arithmetic of math/rand/v2.PCG.
func maskMulAdd(a, b, c maskState) maskState {
	hi, lo := bits.Mul64(a.lo, b.lo)
	lo, carry := bits.Add64(lo, c.lo, 0)
	return maskState{hi + a.hi*b.lo + a.lo*b.hi + c.hi + carry, lo}
}

// The serialized PCG state is two big-endian words in Go 1.27.
// Fall back to the sequential source for unknown encodings.
func readMaskState(src *rand.PCG) (maskState, bool) {
	var buf [20]byte
	b, err := src.AppendBinary(buf[:0])
	if err != nil || len(b) != 20 || string(b[:4]) != "pcg:" {
		return maskState{}, false
	}
	return maskState{binary.BigEndian.Uint64(b[4:12]), binary.BigEndian.Uint64(b[12:])}, true
}

type maskTransition struct{ mul, inc maskState }

func (t maskTransition) apply(s maskState) maskState { return maskMulAdd(s, t.mul, t.inc) }

// Compose powers of the affine transition used in Go's
// math/rand/v2/pcg.go. Output generation stays in the standard library.
func maskJump(n int) maskTransition {
	step := maskTransition{
		mul: maskState{2549297995355413924, 4865540595714422341},
		inc: maskState{6364136223846793005, 1442695040888963407},
	}
	jump := maskTransition{mul: maskState{lo: 1}}
	for ; n > 0; n >>= 1 {
		if n&1 != 0 {
			jump.inc = step.apply(jump.inc)
			jump.mul = maskMulAdd(jump.mul, step.mul, maskState{})
		}
		step.inc = step.apply(step.inc)
		step.mul = maskMulAdd(step.mul, step.mul, maskState{})
	}
	return jump
}

var maskQuarter = maskJump(stepTile / 4)

// Return an all-ones word for retained elements, zero otherwise.
func keepBits(draw, threshold uint64) uint64 {
	_, drop := bits.Sub64(draw&maskBits, threshold, 0)
	return drop - 1
}

// Interleave independent quarters of a tile. The last generator
// advances exactly to the state after the full serial tile.
func maskBlock(r *rand.PCG, threshold uint64, dst []uint64) {
	const q = stepTile / 4
	if len(dst) == stepTile {
		if s, ok := readMaskState(r); ok {
			b1 := maskQuarter.apply(s)
			b2 := maskQuarter.apply(b1)
			b3 := maskQuarter.apply(b2)
			a := *r
			x, y, z := rand.NewPCG(b1.hi, b1.lo), rand.NewPCG(b2.hi, b2.lo), rand.NewPCG(b3.hi, b3.lo)
			for i := range q {
				dst[i] = keepBits(a.Uint64(), threshold)
				dst[i+q] = keepBits(x.Uint64(), threshold)
				dst[i+2*q] = keepBits(y.Uint64(), threshold)
				dst[i+3*q] = keepBits(z.Uint64(), threshold)
			}
			*r = *z
			return
		}
	}
	for i := range dst {
		dst[i] = keepBits(r.Uint64(), threshold)
	}
}
