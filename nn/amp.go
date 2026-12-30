package nn

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Mixed-precision training (§T41). Implements the three techniques of Micikevicius
// et al. 2018 "Mixed Precision Training" (arXiv:1710.03740): (1) an fp32 master
// copy of every weight that the optimizer updates, (2) loss scaling so small
// gradients survive fp16's limited range, (3) fp32 accumulation — already the
// library default (§V10, reductions/GEMM accumulate in f64). Confirmed vs the
// paper + NVIDIA Apex / torch.cuda.amp.GradScaler (§R42).

// LossScaler implements dynamic loss scaling (Micikevicius 2018 §3.2; Apex /
// torch.cuda.amp.GradScaler). The loss is scaled up by Scale before backward;
// gradients are unscaled by 1/Scale before the step. When a gradient overflows
// (inf/nan) the step is SKIPPED and Scale is multiplied by Backoff; after Growth
// consecutive clean steps Scale is multiplied by Growth factor.
type LossScaler struct {
	Scale        float64 // current loss scale (torch default 2^16)
	GrowthFactor float64 // ×Scale after GrowthInterval clean steps (default 2)
	Backoff      float64 // ×Scale on overflow (default 0.5)
	Growth       int     // clean steps required before growing (default 2000)
	clean        int     // consecutive clean steps so far
}

// NewDynamicScaler builds a scaler with the torch/Apex defaults: initial scale
// 2^16, growth ×2 every 2000 clean steps, backoff ×0.5 on overflow.
func NewDynamicScaler() *LossScaler {
	return &LossScaler{Scale: 1 << 16, GrowthFactor: 2, Backoff: 0.5, Growth: 2000}
}

// Update advances the scale after a step. foundInf reports whether any gradient
// was non-finite this step (⇒ the caller must skip the optimizer update). It
// returns the same foundInf for convenient chaining.
func (s *LossScaler) Update(foundInf bool) bool {
	if foundInf {
		s.Scale *= s.Backoff
		if s.Scale < 1 {
			s.Scale = 1 // never underflow the scale itself
		}
		s.clean = 0
		return true
	}
	s.clean++
	if s.clean >= s.Growth {
		s.Scale *= s.GrowthFactor
		s.clean = 0
	}
	return false
}

// MixedPrecision keeps an fp32 master copy of each trainable weight while the
// model computes with a half-precision (f16/bf16) copy. Build it over the exact
// weight tensors the model's forward reads; the optimizer is then built over
// Masters (fp32). Each step: Sync() rounds masters → half into the compute
// tensors, the model runs forward/backward, and UnscaleGrads maps the tape's
// half-weight gradients back to the fp32 masters (unscaled by the loss scale).
//
// Why it matters (Micikevicius §3.1): a weight update lr·grad smaller than the
// weight's fp16 ULP vanishes if applied to an fp16 weight, but accumulates in the
// fp32 master. UnscaleGrads carries the small updates at full precision.
type MixedPrecision struct {
	Masters []*tensor.Tensor // fp32 master weights — the optimizer's params
	Compute []*tensor.Tensor // the model's live weights (fp16/bf16-rounded values)
	Dtype   tensor.Dtype     // F16 or BF16 — the simulated compute precision

	master2compute map[*tensor.Tensor]*tensor.Tensor
}

// NewMixedPrecision builds fp32 masters for the given compute weights and rounds
// them to half precision in place. weights must be the tensors the model forward
// uses; dtype must be F16 or BF16. Panics on a non-half dtype (programmer error).
func NewMixedPrecision(weights []*tensor.Tensor, dtype tensor.Dtype) *MixedPrecision {
	if !dtype.IsFloat16() {
		panic("nn: MixedPrecision dtype must be F16 or BF16")
	}
	mp := &MixedPrecision{
		Compute:        weights,
		Dtype:          dtype,
		master2compute: make(map[*tensor.Tensor]*tensor.Tensor, len(weights)),
	}
	for _, w := range weights {
		m := w.Cast(tensor.F32) // fp32 master snapshot
		mp.Masters = append(mp.Masters, m)
		mp.master2compute[m] = w
	}
	mp.Sync()
	return mp
}

// Sync rounds each fp32 master through the half-precision format back into its
// compute tensor (in place), so the next forward computes with fp16/bf16-limited
// weights. Call it before every forward pass.
func (mp *MixedPrecision) Sync() {
	for i, m := range mp.Masters {
		w := mp.Compute[i]
		// Write directly into dense compute storage. A different half format
		// still needs both conversions in order, as does the generic fallback.
		if mf := flatF32(m); mf != nil && w.IsContiguous() {
			switch {
			case w.Dtype() == tensor.F32:
				wf := flatF32(w)
				if len(mf) < parStepMinElems {
					syncRounded(wf, mf, mp.Dtype)
				} else {
					parStep(len(mf), func(lo, hi int) { syncRounded(wf[lo:hi], mf[lo:hi], mp.Dtype) })
				}
				continue
			case w.Dtype() == mp.Dtype:
				dst := flatHalf(w)
				parStep(len(mf), func(lo, hi int) {
					if mp.Dtype == tensor.F16 {
						half.NarrowF16Words(dst[lo:hi], mf[lo:hi])
					} else {
						half.NarrowBF16Words(dst[lo:hi], mf[lo:hi])
					}
				})
				continue
			}
		}
		src := m.Cast(mp.Dtype).Cast(w.Dtype()) // F32 master → half (round) → w's storage dtype
		if wf, sf := flatF32(w), flatF32(src); wf != nil && sf != nil {
			copy(wf, sf)
		} else if wf, sf := flatF64(w), flatF64(src); wf != nil && sf != nil {
			copy(wf, sf)
		} else {
			for j := range m.Numel() {
				idx := tensor.Unravel(j, m.Shape())
				w.SetF64(src.AtF64(idx...), idx...)
			}
		}
	}
}

// UnscaleGrads returns a GradFn for the optimizer (which holds Masters): it looks
// up each master's compute-weight gradient from `grad`, divides by `scale`, and
// writes it as fp32. If any unscaled gradient is non-finite it sets *foundInf so
// the caller can skip the step and let the scaler back off.
func (mp *MixedPrecision) UnscaleGrads(grad GradFn, scale float64, foundInf *bool) GradFn {
	inv := 1.0 / scale
	return func(master *tensor.Tensor) *tensor.Tensor {
		w, ok := mp.master2compute[master]
		if !ok {
			return nil
		}
		g := grad(w)
		if g == nil {
			return nil
		}
		out := tensor.New(tensor.F32, g.Shape())
		of := flatF32(out) // fresh F32 → contiguous
		// Contiguous fast paths (§base-perf: no per-element Unravel/AtF64/SetF64).
		if gf := flatF32(g); gf != nil {
			if unscaleGradients(of, gf, inv) {
				*foundInf = true
			}
		} else if gf := flatF64(g); gf != nil {
			if unscaleGradients(of, gf, inv) {
				*foundInf = true
			}
		} else if gf := flatHalf(g); gf != nil {
			if unscaleHalfGradients(of, gf, g.Dtype(), inv) {
				*foundInf = true
			}
		} else {
			for j := range g.Numel() {
				idx := tensor.Unravel(j, g.Shape())
				v := g.AtF64(idx...) * inv
				if math.IsInf(v, 0) || math.IsNaN(v) {
					*foundInf = true
				}
				out.SetF64(v, idx...)
			}
		}
		return out
	}
}

func flatHalf(t *tensor.Tensor) []uint16 {
	if !t.Dtype().IsFloat16() || !t.IsContiguous() {
		return nil
	}
	return t.Storage().U16()[t.Offset() : t.Offset()+t.Numel()]
}

// Widen into the final output, then unscale in place while each chunk is hot.
// The original gradient stays intact for other consumers of the tape.
func unscaleHalfGradients(out []float32, grad []uint16, dt tensor.Dtype, inv float64) bool {
	return unscaleChunks(len(grad), func(lo, hi int) bool {
		lo += unscaleHalfPrefix(out[lo:hi], grad[lo:hi], dt, inv)
		if lo == hi {
			return false
		}
		dst := out[lo:hi]
		if dt == tensor.F16 {
			half.WidenF16Words(dst, grad[lo:hi])
		} else {
			half.WidenBF16Words(dst, grad[lo:hi])
		}
		return unscaleChunk(dst, dst, inv)
	})
}

func unscaleGradients[T float32 | float64](out []float32, grad []T, inv float64) bool {
	return unscaleChunks(len(grad), func(lo, hi int) bool { return unscaleChunk(out[lo:hi], grad[lo:hi], inv) })
}

func unscaleChunk[T float32 | float64](dst []float32, g []T, inv float64) bool {
	done, bad := unscaleGradVectorPrefix(dst, g, inv)
	for i, value := range g[done:] {
		v := float64(value) * inv
		if math.IsInf(v, 0) || math.IsNaN(v) {
			bad = true
		}
		dst[done+i] = float32(v)
	}
	return bad
}

func unscaleChunks(n int, chunk func(int, int) bool) bool {
	if n < parStepMinElems {
		return chunk(0, n)
	}
	return parallel.SumF64(n, func(lo, hi int) float64 {
		if chunk(lo, hi) {
			return 1
		}
		return 0
	}) > 0
}

// Keep the temporary half representation in a bounded stack buffer so
// simulated storage can use the same bulk kernels as real half weights.
func syncRounded(dst, src []float32, dt tensor.Dtype) {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" || len(src) < 256 {
		tensor.RoundToHalfF32(dst, src, dt)
		return
	}
	var buf [512]uint16
	for off := 0; off < len(src); off += len(buf) {
		end := min(off+len(buf), len(src))
		words := buf[:end-off]
		if dt == tensor.F16 {
			half.NarrowF16Words(words, src[off:end])
			half.WidenF16Words(dst[off:end], words)
		} else {
			half.NarrowBF16Words(words, src[off:end])
			half.WidenBF16Words(dst[off:end], words)
		}
	}
}
