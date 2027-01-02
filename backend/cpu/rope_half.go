package cpu

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// Each worker widens a single row before writing, including for in-place
// rotation. Keep the angles and both products in FP64 like the reference.
func ropeHalf(x, out *tensor.Tensor, pr backend.RoPEAttrs, seq, width, heads int, inv []float64, posDiv, gain float64, zeta []float64, key ropeFreqKey, backward bool) {
	widen, narrow := half.WidenF16Words, half.NarrowF16Words
	if x.Dtype() == tensor.BF16 {
		widen, narrow = half.WidenBF16Words, half.NarrowBF16Words
	}
	src, dst := halfInput(x), halfInput(out)
	hd, pairs := width/heads, len(inv)
	// Let the pool keep workers active across cached forward/backward
	// calls when there are at least four full bands of elements.
	work := width * 8
	if pr.Profile == nil && zeta == nil && seq*width >= 4*parWorkPerWorker && seq*width < poolDenseMaxWork {
		work = width
	}
	parallelWork(seq, work, func(lo, hi int) {
		buf := getF32Raw(width)
		defer putF32(buf)
		row := *buf
		var cs, sn, sc []float64
		if pr.Profile != nil {
			cs, sn = make([]float64, pairs), make([]float64, pairs)
		} else if zeta != nil {
			sc = make([]float64, pairs)
		}
		for p := lo; p < hi; p++ {
			pos := pr.PosOffset + p
			n := float64(pos)
			if pr.Profile != nil {
				// Profile gain multiplies the trig coefficients before rotation.
				if backward {
					n = -n
				}
				for i, f := range inv {
					s, c := math.Sincos(n * f)
					cs[i], sn[i] = gain*c, gain*s
				}
			} else {
				cs, sn = cachedRoPETrig(key, pos, n/posDiv, inv)
				if sc != nil {
					if pr.XPosDownscale {
						n = -n
					}
					for i, z := range zeta {
						sc[i] = math.Pow(z, n)
					}
				}
			}
			base := p * width
			widen(row, src[base:][:width])
			for h := range heads {
				off := h * hd
				a, b := row[off:][:pairs], row[off+pairs:][:pairs]
				if sc != nil {
					ropeHalfScaled(a, b, cs, sn, sc, backward)
				} else if backward && pr.Profile == nil {
					ropeHalfTranspose(a, b, cs, sn)
				} else {
					ropeHalfRotate(a, b, cs, sn)
				}
			}
			narrow(dst[base:][:width], row)
		}
	})
}

func ropeHalfRotate(a, b []float32, cs, sn []float64) {
	n := len(cs)
	a, b, sn = a[:n], b[:n], sn[:n]
	for i, c := range cs {
		re, im := float64(a[i]), float64(b[i])
		s := sn[i]
		a[i], b[i] = float32(re*c-im*s), float32(im*c+re*s)
	}
}

func ropeHalfTranspose(a, b []float32, cs, sn []float64) {
	n := len(cs)
	a, b, sn = a[:n], b[:n], sn[:n]
	for i, c := range cs {
		re, im := float64(a[i]), float64(b[i])
		s := sn[i]
		a[i], b[i] = float32(re*c+im*s), float32(-re*s+im*c)
	}
}

// xPos scales the output in forward and the incoming gradient in backward.
func ropeHalfScaled(a, b []float32, cs, sn, sc []float64, backward bool) {
	for i, c := range cs {
		re, im := float64(a[i]), float64(b[i])
		s, k := sn[i], sc[i]
		if backward {
			re, im = re*k, im*k
			a[i], b[i] = float32(re*c+im*s), float32(-re*s+im*c)
		} else {
			a[i], b[i] = float32((re*c-im*s)*k), float32((im*c+re*s)*k)
		}
	}
}
