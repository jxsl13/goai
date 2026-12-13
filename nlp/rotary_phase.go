package nlp

import "math"

type rotaryPhase struct {
	sin, cos []float32
}

func (r *rotaryPhase) set(frequencies []float64, position int) {
	if cap(r.sin) < len(frequencies) {
		r.sin, r.cos = make([]float32, len(frequencies)), make([]float32, len(frequencies))
	}
	r.sin, r.cos = r.sin[:len(frequencies)], r.cos[:len(frequencies)]
	for i, f := range frequencies {
		s, c := math.Sincos(float64(position) * f)
		r.sin[i], r.cos[i] = float32(s), float32(c)
	}
}

func (r rotaryPhase) normalizeAndRotate(x, gain []float32, width int, epsilon float32) {
	for start := 0; start < len(x); start += width {
		head := x[start : start+width]
		rmsNormInto(head, head, gain, epsilon)
		r.rotateHead(head)
	}
}

func (r rotaryPhase) rotateHead(head []float32) {
	for i, s := range r.sin {
		j := i + len(r.sin)
		a, b := head[i], head[j]
		c := r.cos[i]
		head[i], head[j] = a*c-b*s, a*s+b*c
	}

}
