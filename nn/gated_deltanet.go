package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// GatedDeltaNet computes the Gated Delta Rule (Yang, Kang, Hofmann, Zhang, van den
// Berg & Kim 2024, "Gated Delta Networks: Improving Mamba2 with Delta Rule",
// arXiv:2412.06464). It unifies the two mechanisms of its predecessors: a scalar,
// data-dependent DECAY gate α_t (Mamba2 / GLA-style forgetting — rapid memory
// clearing) AND the delta-rule error-correction update of DeltaNet (§R170 —
// targeted key overwrite). The previous memory is decayed before the delta write:
//
//	S_t = α_t·S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ
//	    = α_t·S_{t-1} + β_t·(v_t − α_t·S_{t-1} k_t)·k_tᵀ      (memory ∈ ℝ^{d_v×d_k})
//	o_t = S_t q_t
//
// α_t ∈ (0,1) is a per-token scalar (α_t = exp(−softplus(·)); 1 = keep, →0 = forget)
// and β_t ∈ (0,1) is the delta writing strength (σ(·)), both caller-computed; keys
// and queries are L2-normalized like DeltaNet. Two exact reductions: α_t = 1
// recovers plain DeltaNet, and β_t = 0 recovers pure scalar-decay memory
// S_t = α_t·S_{t-1}.
//
// q, k are [seq, d_k]; v is [seq, d_v]; alpha, beta are [seq, 1]. The result is
// [seq, d_v], differentiable w.r.t. q, k, v, alpha and beta.
// On ordinary CPU and BLAS tapes the normalized memory recurrence is
// recorded as a single operation for sequences of two or more tokens.
func GatedDeltaNet(ctx *backend.Context, q, k, v, alpha, beta *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx == nil {
		ctx = backend.NewContext()
	}
	for _, t := range []*tensor.Tensor{q, k, v, alpha, beta} {
		if t.Ndim() != 2 {
			return nil, fmt.Errorf("nn: GatedDeltaNet wants rank-2 inputs, got %v", t.Shape())
		}
	}
	seq, dk := q.Shape()[0], q.Shape()[1]
	if k.Shape()[0] != seq || v.Shape()[0] != seq || alpha.Shape()[0] != seq || beta.Shape()[0] != seq {
		return nil, fmt.Errorf("nn: GatedDeltaNet seq-length mismatch across q/k/v/alpha/beta")
	}
	if k.Shape()[1] != dk {
		return nil, fmt.Errorf("nn: GatedDeltaNet key-dim mismatch: q/k must share d_k=%d", dk)
	}
	if alpha.Shape()[1] != 1 || beta.Shape()[1] != 1 {
		return nil, fmt.Errorf("nn: GatedDeltaNet alpha and beta must be [seq,1]")
	}
	dv := v.Shape()[1]
	if ctx.Recorder == nil && !ctx.HasOpBackendOverrides() && dk == 128 && dv == 128 && q.Dtype() == tensor.F32 {
		if fused, ok := ctx.Backend.(interface {
			GatedDeltaNet128F32(q, k, v, decay, beta *tensor.Tensor) (*tensor.Tensor, bool, error)
		}); ok {
			if out, used, err := fused.GatedDeltaNet128F32(q, k, v, alpha, beta); used || err != nil {
				return out, err
			}
		}
	}
	ex := func(op backend.Op, at backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
		o, err := backend.Execute(ctx, op, in, at)
		if err != nil {
			return nil, err
		}
		return o[0], nil
	}
	qn, err := qkL2NormalizeLastAxis(ctx, q, 1e-12)
	if err != nil {
		return nil, err
	}
	kn, err := qkL2NormalizeLastAxis(ctx, k, 1e-12)
	if err != nil {
		return nil, err
	}
	if ctx.Recorder != nil && seq > 1 && dk > 0 && dv > 0 &&
		q.Dtype() == k.Dtype() && q.Dtype() == v.Dtype() && q.Dtype() == beta.Dtype() &&
		q.Dtype() == alpha.Dtype() && canFuseHost(ctx, backend.OpDeltaRule, q.Dtype()) {
		return ex(backend.OpDeltaRule, nil, qn, kn, v, beta, alpha)
	}
	// Fused typed-F64 fast path: the per-step recurrence otherwise dispatches ~16 backend
	// ops AND heap-allocates ~16 tiny tensors per timestep — O(seq) dispatch/alloc overhead
	// on microscopic [d_v,d_k] work. Run the whole recurrence on raw []float64 with the
	// state S reused in place (same idiom as ssd.go / retention.go / the already-fused
	// kda.go). Bit-identical: backend Mul/Sub/Add/MatMul are plain ascending-order f64
	// loops, reproduced op-for-op here (no reduction reorder, no FMA); the kept
	// qkL2NormalizeLastAxis makes normalization exact. Non-F64 / non-contiguous falls to
	// the dispatch loop below.
	if ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		if qs, ks, vs, als, bs := flatF64(qn), flatF64(kn), flatF64(v), flatF64(alpha), flatF64(beta); qs != nil && ks != nil && vs != nil && als != nil && bs != nil {
			out := tensor.NewOn(ctx.Device(), q.Dtype(), tensor.Shape{seq, dv})
			os := flatF64(out)
			S := make([]float64, dv*dk)
			for t := range seq {
				at, bt := als[t], bs[t]
				krow := ks[t*dk : t*dk+dk : t*dk+dk]
				qrow := qs[t*dk : t*dk+dk : t*dk+dk]
				vrow := vs[t*dv : t*dv+dv : t*dv+dv]
				if t == 0 { // S_0 = (β_0 v_0) k_0ᵀ
					for r := range dv {
						d := bt * vrow[r]
						base := r * dk
						for c := range dk {
							S[base+c] = d * krow[c]
						}
					}
				} else {
					// ONE PASS OVER S, not three. The decay, the delta update and the output
					// projection each streamed the whole dv-by-dk state, and every one of them
					// is independent across rows: row r reads and writes only
					// S[r*dk:(r+1)*dk]. Merged, the row is touched once and stays in cache
					// through all three stages.
					//
					// BIT-IDENTICAL: each element still receives exactly one decay multiply,
					// each output still accumulates over the same c in the same order, and the
					// three stages already ran in this order FOR A GIVEN ROW in the split form.
					for r := range dv {
						base := r * dk
						var p float64 // pred_r = Σ_c decayed[r,c]·k[c]
						for c := range dk {
							S[base+c] *= at // decayed = α_t · S_{t-1}
							p += S[base+c] * krow[c]
						}
						d := bt * (vrow[r] - p) // β_t·e_r
						var o float64           // o_t = S_t q_t, on the row just written
						for c := range dk {
							S[base+c] += d * krow[c] // S += (β_t e) kᵀ
							o += S[base+c] * qrow[c]
						}
						os[t*dv+r] = o
					}
					continue
				}
				for r := range dv { // o_t = S_t q_t
					base := r * dk
					var o float64
					for c := range dk {
						o += S[base+c] * qrow[c]
					}
					os[t*dv+r] = o
				}
			}
			return out, nil
		}
	}
	// Preserve operator routing and the recorded graph for training. A stream
	// state avoids allocating a new value-by-key matrix at every CPU step.
	if seq > 0 && dk > 0 && dv > 0 && ctx.Recorder == nil && ctx.Backend.Name() == backend.CPU && !ctx.HasOpBackendOverrides() {
		hostF32 := func(t *tensor.Tensor) []float32 {
			if t.Device().Kind() != tensor.KindCPU {
				return nil
			}
			return flatF32(t)
		}
		qs, ks, vs, as, bs := hostF32(qn), hostF32(kn), hostF32(v), hostF32(alpha), hostF32(beta)
		if qs != nil && ks != nil && vs != nil && as != nil && bs != nil {
			state, err := NewGatedDeltaState(dk, dv)
			if err != nil {
				return nil, err
			}
			out := tensor.NewOn(ctx.Device(), tensor.F32, tensor.Shape{seq, dv})
			os := out.Storage().F32()
			for i := range seq {
				k0, k1 := i*dk, (i+1)*dk
				v0, v1 := i*dv, (i+1)*dv
				state.step(os[v0:v1], qs[k0:k1], ks[k0:k1], vs[v0:v1], as[i], bs[i])
			}
			return out, nil
		}
	}
	row := func(t *tensor.Tensor, i int) (*tensor.Tensor, error) {
		return ex(backend.OpSlice, backend.SliceAttrs{Axis: 0, Start: i, End: i + 1}, t)
	}
	var state *tensor.Tensor // [d_v, d_k], nil == zero
	outs := make([]*tensor.Tensor, seq)
	for t := range seq {
		kt, err := row(kn, t)
		if err != nil {
			return nil, err
		}
		qt, err := row(qn, t)
		if err != nil {
			return nil, err
		}
		vt, err := row(v, t)
		if err != nil {
			return nil, err
		}
		at, err := row(alpha, t) // [1,1]
		if err != nil {
			return nil, err
		}
		bt, err := row(beta, t) // [1,1]
		if err != nil {
			return nil, err
		}
		ktT, err := ex(backend.OpTranspose, nil, kt) // [d_k,1]
		if err != nil {
			return nil, err
		}
		vtT, err := ex(backend.OpTranspose, nil, vt) // [d_v,1]
		if err != nil {
			return nil, err
		}
		// decay the previous memory: S̃ = α_t·S_{t-1}; error e_t = v_t − S̃ k_t.
		errT := vtT
		var decayed *tensor.Tensor
		if state != nil {
			if decayed, err = ex(backend.OpMul, nil, state, at); err != nil { // [d_v,d_k]*[1,1]
				return nil, err
			}
			pred, err := ex(backend.OpMatMul, nil, decayed, ktT) // [d_v,1]
			if err != nil {
				return nil, err
			}
			if errT, err = ex(backend.OpSub, nil, vtT, pred); err != nil {
				return nil, err
			}
		}
		scaled, err := ex(backend.OpMul, nil, errT, bt) // β_t·e_t
		if err != nil {
			return nil, err
		}
		upd, err := ex(backend.OpMatMul, nil, scaled, kt) // (β_t e_t) k_tᵀ, [d_v,d_k]
		if err != nil {
			return nil, err
		}
		if decayed == nil { // t==0 (state was empty): S_0 = β_0 v_0 k_0ᵀ
			state = upd
		} else if state, err = ex(backend.OpAdd, nil, decayed, upd); err != nil {
			return nil, err
		}
		qtT, err := ex(backend.OpTranspose, nil, qt) // [d_k,1]
		if err != nil {
			return nil, err
		}
		ot, err := ex(backend.OpMatMul, nil, state, qtT) // o_t = S_t q_t, [d_v,1]
		if err != nil {
			return nil, err
		}
		if outs[t], err = ex(backend.OpTranspose, nil, ot); err != nil { // [1,d_v]
			return nil, err
		}
	}
	return ex(backend.OpConcat, backend.ConcatAttrs{Axis: 0}, outs...)
}
