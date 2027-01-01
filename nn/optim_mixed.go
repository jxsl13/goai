package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// A mixed update keeps optimizer state in FP64. Use FP32 tiles when
// both inputs fit exactly, and FP64 tiles when either input requires it.
type mixedUpdate struct {
	adam     *adamF64Coefficients
	mix      *adEMAMixUpdate
	samScale *float64
	filter   *grokfastUpdate
	sf       *scheduleFreeUpdate
	sophia   *Sophia
	mars     *marsUpdate
	sgd      *SGD
	lion     *Lion
	m, v     []float64
}

func (u mixedUpdate) run(p, g *tensor.Tensor) bool {
	if !p.IsContiguous() || optimizerStorageOverlaps(p, g) || (!g.IsContiguous() && g.Ndim() != 2) {
		return false
	}
	if u.mars != nil && u.mars.radius > 0 {
		u.mars.prepareClip(g)
	}
	if p.Dtype() == tensor.F64 || g.Dtype() == tensor.F64 || (u.filter != nil && u.filter.slot != nil && u.filter.slot.Dtype() == tensor.F64) {
		mixedTiles[float64](p, g, u)
	} else {
		mixedTiles[float32](p, g, u)
	}
	return true
}

const stepTile = 1024

func mixedTiles[T float32 | float64](p, g *tensor.Tensor, u mixedUpdate) {
	if !g.IsContiguous() {
		mixedMatrix[T](p, g, u)
		return
	}
	body := func(lo, hi int) { mixedRange[T](p, g, u, lo, hi) }
	n := p.Numel()
	// Even rank-16 adapters have enough independent moment updates
	// to amortize a few workers below the dense optimizer threshold.
	const grain = 1 << 14
	if (u.adam != nil || u.lion != nil || u.sf != nil || u.sophia != nil || u.mars != nil || u.mix != nil) && n >= 2*grain && n < parStepMinElems && parallel.Workers() > 1 {
		parallel.Rows((n+grain-1)/grain, func(lo, hi int) { body(lo*grain, min(hi*grain, n)) })
		return
	}
	parStep(n, body)
}

func mixedRange[T float32 | float64](p, g *tensor.Tensor, u mixedUpdate, lo, hi int) {
	if u.filter != nil || (u.sgd != nil && p.Dtype() == tensor.F16) {
		lo += u.directHalfPrefix(p, g, lo, hi)
	} else {
		lo += u.bf16Prefix(p, g, lo, hi)
	}
	if lo == hi {
		return
	}
	var params, grads [stepTile]T
	for base := lo; base < hi; base += stepTile {
		end := min(base+stepTile, hi)
		weights := stepWeights(p, base, end, params[:end-base], u)
		grad := loadStepTile(g, base, end, grads[:end-base])
		updateTile(weights, grad, base, u)
		storeStepTile(p, base, end, weights)
	}
}

// A transposed projection gradient has poor locality when scanned
// one row at a time. Gather adjacent rows together, then update each
// contiguous parameter segment with its matching slice of moments.
func mixedMatrix[T float32 | float64](p, g *tensor.Tensor, u mixedUpdate) {
	const height, width = 16, 64
	rows, cols := g.Shape()[0], g.Shape()[1]
	rs, cs := g.Strides()[0], g.Strides()[1]
	parStepRows(rows, p.Numel(), func(lo, hi int) {
		var params [width]T
		var grad [height * width]T
		for i := lo; i < hi; i += height {
			nr := min(height, hi-i)
			for j := 0; j < cols; j += width {
				nc := min(width, cols-j)
				offset := g.Offset() + i*rs + j*cs
				switch g.Dtype() {
				case tensor.F32:
					strided.GatherMatrix(grad[:], g.Storage().F32(), nr, nc, width, rs, cs, offset)
				case tensor.F64:
					strided.GatherMatrix(grad[:], g.Storage().F64(), nr, nc, width, rs, cs, offset)
				default:
					if f, ok := any(grad[:]).([]float32); ok {
						half.WidenMatrix(f, g.Storage().U16(), nr, nc, width, rs, cs, offset, g.Dtype() == tensor.BF16)
					} else {
						var tmp [height * width]float32
						half.WidenMatrix(tmp[:], g.Storage().U16(), nr, nc, width, rs, cs, offset, g.Dtype() == tensor.BF16)
						for r := range nr {
							for c := range nc {
								grad[r*width+c] = T(tmp[r*width+c])
							}
						}
					}
				}
				for r := range nr {
					base := (i+r)*cols + j
					weights := stepWeights(p, base, base+nc, params[:nc], u)
					updateTile(weights, grad[r*width:][:nc], base, u)
					storeStepTile(p, base, base+nc, weights)
				}
			}
		}
	})
}

// Slice native storage directly. Convert narrower arguments
// into the caller's bounded scratch space.
func loadStepTile[T float32 | float64](x *tensor.Tensor, lo, hi int, buf []T) []T {
	lo += x.Offset()
	hi += x.Offset()
	switch x.Dtype() {
	case tensor.F64:
		return any(x.Storage().F64()[lo:hi]).([]T)
	case tensor.F32:
		d := x.Storage().F32()[lo:hi]
		if s, ok := any(d).([]T); ok {
			return s
		}
		for i, v := range d {
			buf[i] = T(v)
		}
	case tensor.F16, tensor.BF16:
		d := x.Storage().U16()[lo:hi]
		if s, ok := any(buf).([]float32); ok {
			if x.Dtype() == tensor.F16 {
				half.WidenF16Words(s, d)
			} else {
				half.WidenBF16Words(s, d)
			}
		} else if x.Dtype() == tensor.F16 {
			for i, v := range d {
				buf[i] = T(half.WidenF16(v))
			}
		} else {
			for i, v := range d {
				buf[i] = T(half.WidenBF16(v))
			}
		}
	}
	return buf
}

func storeStepTile[T float32 | float64](p *tensor.Tensor, lo, hi int, weights []T) {
	lo += p.Offset()
	hi += p.Offset()
	if p.Dtype() == tensor.F32 {
		if s, ok := any(weights).([]float64); ok {
			d := p.Storage().F32()[lo:hi]
			for i, v := range s {
				d[i] = float32(v)
			}
		}
	} else if p.Dtype().IsFloat16() {
		d := p.Storage().U16()[lo:hi]
		if s, ok := any(weights).([]float32); ok {
			if p.Dtype() == tensor.F16 {
				half.NarrowF16Words(d, s)
			} else {
				half.NarrowBF16Words(d, s)
			}
		} else if p.Dtype() == tensor.F16 {
			for i, v := range weights {
				d[i] = half.NarrowF16(float32(v))
			}
		} else {
			for i, v := range weights {
				d[i] = half.NarrowBF16(float32(v))
			}
		}
	}
}

// Match the generic accessor path. The explicit FP64 conversions
// round the gradient contribution before adding the previous moment,
// which matters on machines that contract a multiply and add.
func updateTile[T float32 | float64](p, g []T, base int, u mixedUpdate) {
	var m []float64
	if u.m != nil {
		m = u.m[base : base+len(p)]
	}
	switch {
	case u.filter != nil:
		grokfastTile(p, g, m, base, u.filter)
	case u.samScale != nil:
		samAscend(p, g, m, *u.samScale)
	case u.mix != nil:
		adEMAMixTile(p, g, m, u.mix.slow[base:base+len(p)], u.v[base:base+len(p)], u.mix)
	case u.mars != nil:
		marsTile(p, g, m, u.v[base:base+len(p)], u.mars.prev[base:base+len(p)], u.mars)
	case u.sophia != nil:
		s := u.sophia
		h := u.v[base : base+len(p)]
		beta, gamma, eps, lr := s.Beta1, s.Gamma, s.Eps, s.LR
		decay := 1 - lr*s.WeightDecay
		for i := sophiaPrefix(p, g, m, h, s, decay); i < len(g); i++ {
			val := g[i]
			// The original Sophia loop rounds the old momentum term
			// before adding the new gradient contribution.
			mi := float64(beta*m[i]) + (1-beta)*float64(val)
			m[i] = mi
			// Positive finite floors allow the compiler to inline max.
			// Retain math.Max for exceptional inputs and signed zero.
			denom := gamma * h[i]
			if eps > 0 && eps < math.Inf(1) && denom == denom {
				denom = max(denom, eps)
			} else {
				denom = math.Max(denom, eps)
			}
			ratio := mi / denom
			p[i] = T(float64(p[i])*decay - lr*max(-1, min(1, ratio)))
		}
	case u.sf != nil:
		scheduleFreeTile(p, g, base, u.sf, u.v)
	case u.adam != nil:
		r := u.adam
		v := u.v[base : base+len(p)]
		done := 0
		if pf, ok := any(p).([]float32); ok {
			done = adamMixed32Prefix(pf, any(g).([]float32), m, v, r)
		} else {
			done = adamMixed64Prefix(any(p).([]float64), any(g).([]float64), m, v, r)
		}
		for i := done; i < len(g); i++ {
			gv := float64(g[i])
			m[i] = r.beta1*m[i] + float64(r.oneMinusBeta1*gv)
			v[i] = r.beta2*v[i] + float64(r.oneMinusBeta2*gv*gv)
			mh := m[i] * r.invCorrection1
			vh := v[i] * r.invCorrection2
			p[i] = T(float64(p[i])*r.decay - r.lr*mh/(math.Sqrt(vh)+r.eps))
		}
	case u.sgd != nil:
		s := u.sgd
		done := 0
		if sgdVectorEligible(len(u.m), m != nil) {
			if pf, ok := any(p).([]float32); ok {
				done = sgdF32VectorPrefix(pf, any(g).([]float32), m, 0, len(p), s.LR, s.Momentum)
			} else {
				done = sgdF64VectorPrefix(any(p).([]float64), any(g).([]float64), m, 0, len(p), s.LR, s.Momentum)
			}
		}
		for i := done; i < len(g); i++ {
			gv := float64(g[i])
			if m != nil {
				m[i] = s.Momentum*m[i] + gv
				gv = m[i]
			}
			p[i] = T(float64(p[i]) - s.LR*gv)
		}
	default:
		l := u.lion
		for i := lionMixedPrefix(p, g, m, l); i < len(g); i++ {
			gv := float64(g[i])
			c := l.Beta1*m[i] + float64((1-l.Beta1)*gv)
			pv := float64(p[i])
			p[i] = T(pv - l.LR*(signf(c)+l.WeightDecay*pv))
			m[i] = l.Beta2*m[i] + float64((1-l.Beta2)*gv)
		}
	}
}

// loadStepRow gathers one logical gradient row segment into a worker tile.
func loadStepRow[T float32 | float64](dst []T, g *tensor.Tensor, row, col int) {
	rs, cs := g.Strides()[0], g.Strides()[1]
	off := g.Offset() + row*rs + col*cs
	n := len(dst)
	switch g.Dtype() {
	case tensor.F32:
		strided.GatherMatrix(dst, g.Storage().F32(), 1, n, n, rs, cs, off)
	case tensor.F64:
		strided.GatherMatrix(dst, g.Storage().F64(), 1, n, n, rs, cs, off)
	default:
		if f, ok := any(dst).([]float32); ok {
			half.WidenMatrix(f, g.Storage().U16(), 1, n, n, rs, cs, off, g.Dtype() == tensor.BF16)
		} else {
			var tmp [stepTile]float32
			half.WidenMatrix(tmp[:], g.Storage().U16(), 1, n, n, rs, cs, off, g.Dtype() == tensor.BF16)
			for j := range dst {
				dst[j] = T(tmp[j])
			}
		}
	}
}
