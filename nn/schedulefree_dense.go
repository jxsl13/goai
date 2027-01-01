package nn

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

type scheduleFreeUpdate struct {
	s           *ScheduleFree
	z, x        []float64
	lr, ck, bc2 float64
}

// Schedule-Free reconstructs weights from state. Gradient filters also
// overwrite the destination without reading its previous contents.
func stepWeights[T float32 | float64](p *tensor.Tensor, lo, hi int, buf []T, u mixedUpdate) []T {
	if u.sf != nil || u.filter != nil {
		return stepDestination(p, lo, hi, buf)
	}
	return loadStepTile(p, lo, hi, buf)
}

// Match storeStepTile: write directly for the native type, and use
// the worker buffer when the destination needs narrowing.
func stepDestination[T float32 | float64](p *tensor.Tensor, lo, hi int, buf []T) []T {
	offset := p.Offset()
	if p.Dtype() == tensor.F64 {
		return any(p.Storage().F64()[offset+lo : offset+hi]).([]T)
	}
	if p.Dtype() == tensor.F32 {
		if dst, ok := any(p.Storage().F32()[offset+lo : offset+hi]).([]T); ok {
			return dst
		}
	}
	return buf
}

func scheduleFreeTile[T float32 | float64](dst, g []T, base int, u *scheduleFreeUpdate, v []float64) {
	s := u.s
	x, z := u.x[base:base+len(g)], u.z[base:base+len(g)]
	if v != nil {
		v = v[base : base+len(g)]
	}
	beta, decay, beta2, eps := s.Beta, s.WeightDecay, s.Beta2, s.Eps
	lr, ck, bc2 := u.lr, u.ck, u.bc2
	for i, raw := range g {
		zi, xi := z[i], x[i]
		y := (1-beta)*zi + beta*xi
		gv := float64(raw) + decay*y
		step := gv
		if s.adam {
			v[i] = beta2*v[i] + (1-beta2)*gv*gv
			step = gv / (math.Sqrt(v[i]/bc2) + eps)
		}
		zi -= lr * step
		xi = (1-ck)*xi + ck*zi
		z[i], x[i] = zi, xi
		dst[i] = T((1-beta)*zi + beta*xi)
	}
}

func writeSchedulePoint[T float32 | float64](dst []T, x, z []float64, beta float64, train bool) {
	if train {
		for i, val := range x {
			dst[i] = T((1-beta)*z[i] + beta*val)
		}
	} else {
		for i, val := range x {
			dst[i] = T(val)
		}
	}
}
