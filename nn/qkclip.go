package nn

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// MaxAttentionLogits returns, per head, the maximum pre-softmax attention logit
// max_{i,j} scale·⟨qᵢ,kⱼ⟩ over a probe batch's projected activations q,k
// [seq, heads·dk] (§T550, the quantity Kimi K2's QK-Clip monitors — exploding
// max logits are the instability Muon induces at scale). causal restricts to
// j ≤ i. Host utility (training-loop instrumentation, not on the tape).
func MaxAttentionLogits(q, k *tensor.Tensor, heads int, scale float64, causal bool) ([]float64, error) {
	if q.Ndim() != 2 || k.Ndim() != 2 || q.Shape()[1] != k.Shape()[1] {
		return nil, fmt.Errorf("nn: MaxAttentionLogits wants q,k [seq,dm] with equal dm, got %v/%v", q.Shape(), k.Shape())
	}
	dm := q.Shape()[1]
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("nn: dm %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	sq, sk := q.Shape()[0], k.Shape()[0]
	out := make([]float64, heads)
	if sq == 0 || sk == 0 {
		for h := range out {
			out[h] = math.Inf(-1)
		}
		return out, nil
	}
	if (q.Dtype() == tensor.F32 || q.Dtype().IsFloat16()) && (k.Dtype() == tensor.F32 || k.Dtype().IsFloat16()) && dk > 0 {
		// Half inputs widen exactly into FP32. For views without dense
		// rows, gather just the current head before the quadratic scan.
		if causal {
			sk = min(sk, sq)
		}
		qs, ks := flatF32(q), flatF32(k)
		parallelRows(heads, sq*sk*dk, func(lo, hi int) {
			x, y, stride := qs, ks, dm
			pack := qs == nil || ks == nil
			if pack {
				stride = dk
				n := (sq + sk) * dk
				var tmp []float32
				if n <= 1<<20 {
					tmp = qkHeadPool.Alloc(tensor.F32, n).([]float32)
					defer qkHeadPool.Free(tmp)
				} else {
					tmp = make([]float32, n)
				}
				x, y = tmp[:sq*dk], tmp[sq*dk:]
			}
			for h := lo; h < hi; h++ {
				offset := h * dk
				if pack {
					qkGatherHead(x, q, sq, dk, offset)
					qkGatherHead(y, k, sk, dk, offset)
					offset = 0
				}
				if peak, ok := qkPeakAMX(x, y, offset, sq, sk, stride, dk, scale, causal); ok {
					out[h] = peak
				} else {
					out[h] = qkPeakF32(x, y, offset, sq, sk, stride, dk, scale, causal)
				}
			}
		})
		return out, nil
	}
	dm2 := k.Shape()[1]
	// F64 fast path: q[i] and k[j] were re-dispatched via AtF64 across the O(heads·seq²·dk)
	// score scan (q per j, k per i). Hoist the query row, walk k's row contiguously, and
	// break the serial-dot FADD latency chain with four independent accumulators.
	// TOLERANCE-GATED ~1 ulp: the 4-way reassociation of the dk-dot shifts each score (and
	// thus the per-head max, possibly its argmax) by ~1 ulp vs the ascending-d AtF64
	// fallback below — well within the QK-clip tests' 1e-9/1e-12 gates.
	if qs, ks := flatF64(q), flatF64(k); qs != nil && ks != nil {
		// Heads are independent: each head computes the scalar out[h] over its own q/k column
		// slice (shared read-only) with only local scratch, so the head loop fans out over
		// GOMAXPROCS bit-identically to the serial fast path. Gated on heads·sq·sk·dk.
		parallelRows(heads, sq*sk*dk, func(hlo, hhi int) {
			for h := hlo; h < hhi; h++ {
				m := math.Inf(-1)
				off := h * dk
				for i := range sq {
					qrow := qs[i*dm+off : i*dm+off+dk : i*dm+off+dk]
					jmax := sk
					if causal && i+1 < sk {
						jmax = i + 1
					}
					for j := range jmax {
						krow := ks[j*dm2+off : j*dm2+off+dk : j*dm2+off+dk]
						var s0, s1, s2, s3 float64
						d := 0
						for ; d+4 <= dk; d += 4 {
							s0 += qrow[d] * krow[d]
							s1 += qrow[d+1] * krow[d+1]
							s2 += qrow[d+2] * krow[d+2]
							s3 += qrow[d+3] * krow[d+3]
						}
						s := s0 + s1 + s2 + s3
						//perfscan:ignore PS3010 host probe util + already flatF64 fastpath (AtF64 fallback)
						for ; d < dk; d++ {
							s += qrow[d] * krow[d]
						}
						if s*scale > m {
							m = s * scale
						}
					}
				}
				out[h] = m
			}
		})
		return out, nil
	}
	// Same per-head independence as the fast path.
	parallelRows(heads, sq*sk*dk, func(hlo, hhi int) {
		for h := hlo; h < hhi; h++ {
			m := math.Inf(-1)
			off := h * dk
			for i := range sq {
				jmax := sk
				if causal && i+1 < sk {
					jmax = i + 1
				}
				for j := range jmax {
					var s float64
					for d := range dk {
						s += q.AtF64(i, off+d) * k.AtF64(j, off+d)
					}
					if s*scale > m {
						m = s * scale
					}
				}
			}
			out[h] = m
		}
	})
	return out, nil
}

// QKClip applies Kimi K2's QK-Clip (Team Kimi 2025, arXiv:2507.20534 — the
// MuonClip ingredient): for every head h whose observed max attention logit
// exceeds tau, the head's query and key projection columns are rescaled IN PLACE
// by √(tau/maxLogit[h]) each, so the head's logits shrink by exactly
// tau/maxLogit[h] — capping them at tau — while heads within budget stay
// BIT-untouched. Wq/Wk are [dm, heads·dk] with head h owning columns
// h·dk..(h+1)·dk (the MHA layout). Applied after each optimizer step (typically
// with Muon, whose orthogonalized updates are what drives logit growth at
// scale); returns the number of clipped heads. maxLogits comes from
// MaxAttentionLogits on a probe forward.
func QKClip(wq, wk *tensor.Tensor, heads int, maxLogits []float64, tau float64) (int, error) {
	if wq.Ndim() != 2 || wk.Ndim() != 2 {
		return 0, fmt.Errorf("nn: QKClip wants rank-2 Wq/Wk")
	}
	dm := wq.Shape()[1]
	if wk.Shape()[1] != dm {
		return 0, fmt.Errorf("nn: QKClip Wq/Wk output dims differ: %d vs %d", dm, wk.Shape()[1])
	}
	if heads <= 0 || dm%heads != 0 || len(maxLogits) != heads {
		return 0, fmt.Errorf("nn: QKClip needs dm %d divisible by heads %d and one max logit per head", dm, heads)
	}
	if tau <= 0 {
		return 0, fmt.Errorf("nn: QKClip needs tau > 0, got %g", tau)
	}
	dk := dm / heads
	clipped := 0
	for h := range heads {
		if maxLogits[h] <= tau {
			continue
		}
		gamma := math.Sqrt(tau / maxLogits[h])
		for _, w := range []*tensor.Tensor{wq, wk} {
			rows := w.Shape()[0]
			if data := flatF32(w); data != nil {
				scaleQKColumns(data, rows, dm, h*dk, dk, gamma)
				continue
			}
			if data := flatF64(w); data != nil {
				scaleQKColumns(data, rows, dm, h*dk, dk, gamma)
				continue
			}
			if data := flatHalf(w); data != nil {
				parStepRows(rows, rows*dk, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						row := data[i*dm+h*dk:][:dk]
						scaleHalfGradients(row, row, w.Dtype(), gamma)
					}
				})
				continue
			}
			for r := range rows {
				//perfscan:ignore PS1001 rare per-step corrective rescale, clipped heads only
				for c := h * dk; c < (h+1)*dk; c++ {
					w.SetF64(w.AtF64(r, c)*gamma, r, c)
				}
			}
		}
		clipped++
	}
	return clipped, nil
}

// Evaluate four keys per query load. Each individual dot product still
// accumulates in ascending feature order, including for cancellation.
func qkPeakF32(q, k []float32, offset, sq, sk, stride, dk int, scale float64, causal bool) float64 {
	peak := math.Inf(-1)
	for i := range sq {
		query := q[i*stride+offset:][:dk]
		end := sk
		if causal {
			end = min(end, i+1)
		}
		j := 0
		for ; j+3 < end; j += 4 {
			start := j*stride + offset
			a, b := k[start:][:dk], k[start+stride:][:dk]
			c, d := k[start+2*stride:][:dk], k[start+3*stride:][:dk]
			var x0, x1, x2, x3 float64
			for f, v := range query {
				x := float64(v)
				x0 += x * float64(a[f])
				x1 += x * float64(b[f])
				x2 += x * float64(c[f])
				x3 += x * float64(d[f])
			}
			for _, dot := range [4]float64{x0, x1, x2, x3} {
				if score := dot * scale; score > peak {
					peak = score
				}
			}
		}
		for ; j < end; j++ {
			key := k[j*stride+offset:][:dk]
			var sum float64
			for f, v := range query {
				sum += float64(v) * float64(key[f])
			}
			if score := sum * scale; score > peak {
				peak = score
			}
		}
	}
	return peak
}

func scaleQKColumns[T float32 | float64](data []T, rows, stride, offset, width int, scale float64) {
	parStepRows(rows, rows*width, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			columns := data[i*stride+offset:][:width]
			scaleClippedGradients(columns, columns, scale)
		}
	})
}

var qkHeadPool = tensor.NewPool()

func qkGatherHead(dst []float32, t *tensor.Tensor, rows, dk, offset int) {
	rs, cs := t.Strides()[0], t.Strides()[1]
	start := t.Offset() + offset*cs
	if t.Dtype() == tensor.F32 {
		strided.GatherMatrix(dst, t.Storage().F32(), rows, dk, dk, rs, cs, start)
	} else {
		if cs == 1 {
			src := t.Storage().U16()
			for i := range rows {
				from, to := src[start+i*rs:][:dk], dst[i*dk:][:dk]
				if t.Dtype() == tensor.F16 {
					half.WidenF16Words(to, from)
				} else {
					half.WidenBF16Words(to, from)
				}
			}
			return
		}
		half.WidenMatrix(dst, t.Storage().U16(), rows, dk, dk, rs, cs, start, t.Dtype() == tensor.BF16)
	}
}
