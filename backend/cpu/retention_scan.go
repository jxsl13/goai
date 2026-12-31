package cpu

import (
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Retention costs O(L*dk*dv) with a state and O(L²*(dk+dv))
// with pairwise scores. Keep the ordered pairwise path for short or
// unusually wide heads, FP64 and exceptions. Non-finite inputs can
// propagate differently through an outer product.
func retentionScanEligible(l, k, v int, gamma float64, inputs ...*tensor.Tensor) bool {
	if l < 128 || min(k, v) < 1 || min(k, v) > l/2 || max(k, v) > 4096 || !(gamma >= 0 && gamma <= 1) {
		return false
	}
	for _, x := range inputs {
		if x.Dtype() != tensor.F32 || !simd.AllFiniteF32(x.Storage().F32()[:x.Numel()]) {
			return false
		}
	}
	return true
}

// Each worker owns complete output columns. Its state holds just
// eight columns of S[t] = gamma*S[t-1] + K[t]ᵀ V[t].
func retentionScanForward(q, k, v, out []float32, l, kd, vd int, gamma float64) {
	parallelWork((vd+7)/8, 8*l*kd, func(lo, hi int) {
		buf := getF64Raw(8 * kd)
		defer putF64(buf)
		for i := lo; i < hi; i++ {
			retentionColumns(q, k, v, out, l, kd, vd, 8*i, gamma, false, *buf)
		}
	})
}

// With output cotangent G, dQ is the forward scan (G,V,K).
// Reversing time gives dK from (V,G,Q) and dV from (K,Q,G).
// All three are independent, so one dispatch covers every gradient.
func retentionScanBackward(q, k, v, g, dq, dk, dv []float32, l, kd, vd int, gamma float64) {
	kt := (kd + 7) / 8
	vt := (vd + 7) / 8
	parallelWork(2*kt+vt, 8*l*min(kd, vd), func(lo, hi int) {
		buf := getF64Raw(8 * max(kd, vd))
		defer putF64(buf)
		for i := lo; i < hi; i++ {
			switch {
			case i < kt:
				retentionColumns(g, v, k, dq, l, vd, kd, 8*i, gamma, false, *buf)
			case i < 2*kt:
				retentionColumns(v, g, q, dk, l, vd, kd, 8*(i-kt), gamma, true, *buf)
			default:
				retentionColumns(k, q, g, dv, l, kd, vd, 8*(i-2*kt), gamma, true, *buf)
			}
		}
	})
}

// Update the state and contract Q against that new state together.
// All arithmetic stays in FP64 until the final store to the output.
func retentionColumns(q, k, v, out []float32, l, kd, vd, col int, gamma float64, reverse bool, state []float64) {
	state = state[:8*kd]
	clear(state)
	start, step := 0, 1
	if reverse {
		start, step = l-1, -1
	}
	if vd-col >= 8 && kd%2 == 0 && retentionEight(q, k, v, out, state, l, kd, vd, col, start, step, gamma) {
		return
	}
	retentionPortable(q, k, v, out, l, kd, vd, col, start, step, gamma, state)
}

func retentionPortable(q, k, v, out []float32, l, kd, vd, col, start, step int, gamma float64, state []float64) {
	n := min(vd-col, 8)
	for t := start; t >= 0 && t < l; t += step {
		base := t*vd + col
		var vals [8]float64
		for j := range n {
			vals[j] = float64(v[base+j])
		}
		var s0, s1, s2, s3, s4, s5, s6, s7 float64
		qr, kr := q[t*kd:][:kd], k[t*kd:][:kd]
		for j, vq := range qr {
			x, y := float64(vq), float64(kr[j])
			r := state[8*j:][:8]
			r[0] = gamma*r[0] + y*vals[0]
			r[1] = gamma*r[1] + y*vals[1]
			r[2] = gamma*r[2] + y*vals[2]
			r[3] = gamma*r[3] + y*vals[3]
			r[4] = gamma*r[4] + y*vals[4]
			r[5] = gamma*r[5] + y*vals[5]
			r[6] = gamma*r[6] + y*vals[6]
			r[7] = gamma*r[7] + y*vals[7]
			s0 += x * r[0]
			s1 += x * r[1]
			s2 += x * r[2]
			s3 += x * r[3]
			s4 += x * r[4]
			s5 += x * r[5]
			s6 += x * r[6]
			s7 += x * r[7]
		}
		result := [8]float32{float32(s0), float32(s1), float32(s2), float32(s3), float32(s4), float32(s5), float32(s6), float32(s7)}
		copy(out[base:][:n], result[:n])
	}
}
