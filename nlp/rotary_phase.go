package nlp

import (
	"github.com/jxsl13/goai/tensor"
	"math"
)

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

func rotateAttentionHeads(q, k *tensor.Tensor, width int, frequencies []float64, pos int, phase *rotaryPhase) {
	qWidth, kWidth := q.Shape()[1], k.Shape()[1]
	qValues := q.Storage().F32()[q.Offset():]
	kValues := k.Storage().F32()[k.Offset():]
	for row := range q.Shape()[0] {
		phase.set(frequencies, pos+row)
		for _, features := range [][]float32{qValues[row*qWidth:][:qWidth], kValues[row*kWidth:][:kWidth]} {
			for head := 0; head < len(features); head += width {
				phase.rotateHead(features[head:][:width])
			}
		}
	}
}

func sigmoidAttentionHeads(y, gate *tensor.Tensor, width int) {
	values := y.Storage().F32()[y.Offset():]
	logits := gate.Contiguous()
	scores := logits.Storage().F32()[logits.Offset():][:logits.Numel()]
	for head, logit := range scores {
		scale := float32(1 / (1 + math.Exp(-float64(logit))))
		features := values[head*width:][:width]
		for i := range features {
			features[i] *= scale
		}
	}
}
