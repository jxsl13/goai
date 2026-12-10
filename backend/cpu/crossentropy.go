package cpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// F32 cross-entropy on the vexp leaf (§T664): the fused loss + its gradient
// were hot cpu→ref fallbacks on the f32 GPT training step (fwd 3.5% + bwd
// 7.2% of the §V22 op-profile) — serial rows with scalar f64 math.Exp per
// logit, and the backward evaluating every exp TWICE (once for the row sum,
// once for p). These kernels keep ref's exact row math (ADR-0007: stable
// max-shift softmax, label smoothing §R52, PaLM z-loss §R113 — same formulas,
// same errors) but evaluate f32-native: the per-row exp+sum runs through
// vexpRowF32 (the shared 4-wide NEON exp band, vexp.go), the backward reuses
// that single exp pass for p (dz doubles as the scratch row), and rows split
// across the worker pool. Per-row results are deterministic (the batch mean
// sums a per-row loss array serially, in order). Gated exactly like the other
// vexp paths: registered when vexpF32Fast and only for F32. Other builds
// and F64 use the exact parallel kernels. The SIMD numerics ride the
// ADR-0021 tolerant-parity budget (rtol 2e-3):
// the vexp poly adds ~3e-7 relative, the 4-lane f32 row sum ≤ c/4·2⁻²⁴
// (~6e-5 at c=4096), both orders inside budget (TestCPUCrossEntropyParity).

// crossEntropyKernelCPU: loss = mean over rows of lse − Σₖ q'(k)·z[k]
// (+ zl·lse²), q'(k) = (1−ε)·δ(k,tᵢ) + ε/c. Same guards and error text
// shape as ref's crossEntropyKernel.
func crossEntropyKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("cpu: crossentropy wants (logits, targets), got %d inputs", len(in))
	}
	z, tg := in[0], in[1]
	if z.Ndim() != 2 || tg.Ndim() != 1 {
		return nil, fmt.Errorf("cpu: crossentropy needs logits rank-2 and targets rank-1, got %dD, %dD", z.Ndim(), tg.Ndim())
	}
	b, c := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != b {
		return nil, fmt.Errorf("cpu: crossentropy targets len %d != batch %d", tg.Shape()[0], b)
	}
	if b == 0 {
		return nil, fmt.Errorf("cpu: crossentropy on empty batch")
	}
	pa, _ := attrs.(backend.CrossEntropyAttrs)
	eps := pa.LabelSmoothing
	if eps < 0 || eps >= 1 {
		return nil, fmt.Errorf("cpu: crossentropy label_smoothing %g out of [0,1)", eps)
	}
	if pa.ZLoss < 0 {
		return nil, fmt.Errorf("cpu: crossentropy z_loss coefficient %g must be ≥ 0", pa.ZLoss)
	}
	if pa.HasIgnoreIndex || pa.Reduction != backend.ReductionMean {
		// Masked rows and non-mean reductions use the exact path.
		return crossEntropyExactCPU(ctx, in, attrs)
	}

	// Targets validated serially up front (cheap, b reads) so the parallel row
	// loop below is error-free; first bad index reported like ref's serial loop.
	tis := make([]int, b)
	for i := range b {
		ti := int(tg.AtF64(i))
		if ti < 0 || ti >= c {
			return nil, fmt.Errorf("cpu: crossentropy target %d out of range [0,%d)", ti, c)
		}
		tis[i] = ti
	}

	zs := z.Contiguous().Storage().F32()
	losses := make([]float64, b) // per-row losses: parallel fill, serial sum (deterministic)
	parallelWork(b, 8*c, func(lo, hi int) {
		//perfscan:ignore PS6008 already per-band scratch (once per chunk), not per-row
		scratch := make([]float32, c)
		//perfscan:ignore PS4002 math.Log one-per-row not per-element; c-wide exp already vexp'd
		for i := lo; i < hi; i++ {
			row := zs[i*c : (i+1)*c : (i+1)*c]
			m := rowMaxF32(row)                  // AVX2/NEON SIMD, scalar −Inf-start reduction elsewhere
			sum := vexpRowToF32(scratch, row, m) // exp(z−m) + 8-lane f32 sum (AVX) / NEON / scalar
			lse := float64(m) + math.Log(float64(sum))
			loss := lse - float64(row[tis[i]])
			if eps != 0 {
				var rowSum float64
				for _, v := range row {
					rowSum += float64(v)
				}
				//perfscan:ignore PS3020 per-row scalar label-smoothing, not a per-element indexed loop
				loss = lse - (1-eps)*float64(row[tis[i]]) - (eps/float64(c))*rowSum
			}
			if pa.ZLoss != 0 {
				loss += pa.ZLoss * lse * lse // PaLM z-loss (§R113)
			}
			losses[i] = loss
		}
	})
	var total float64
	for _, l := range losses {
		total += l
	}
	out := tensor.NewOn(ctx.Device(), z.Dtype(), tensor.Shape{})
	out.SetF64(total / float64(b))
	return []*tensor.Tensor{out}, nil
}

// crossEntropyBackwardKernelCPU: dz[i,k] = g·(p_k − q'_k + 2·zl·lse·p_k)/b per
// row (ADR-0007) — ONE vexp pass per row: dz's row doubles as the exp scratch
// (copy z row in, exp in place, then scale to the gradient), where ref's
// scalar loop paid math.Exp twice per logit. An out-of-range backward
// target contributes no target adjustment, as in the reference kernel.
func crossEntropyBackwardKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: crossentropy-backward wants (z, targets, g), got %d", len(in))
	}
	z, tg, g := in[0], in[1], in[2]
	if z.Ndim() != 2 || tg.Ndim() != 1 {
		return nil, fmt.Errorf("cpu: crossentropy-backward needs z rank-2 and targets rank-1, got %dD/%dD", z.Ndim(), tg.Ndim())
	}
	b, c := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != b {
		return nil, fmt.Errorf("cpu: crossentropy-backward targets len %d != batch %d", tg.Shape()[0], b)
	}
	pX, _ := attrs.(backend.CrossEntropyAttrs)
	if pX.HasIgnoreIndex || pX.Reduction != backend.ReductionMean {
		return crossEntropyBackwardExactCPU(ctx, in, attrs)
	}
	eps := float32(pX.LabelSmoothing)
	zl := pX.ZLoss
	gv := g.AtF64()
	dz := tensor.NewOn(ctx.Device(), z.Dtype(), z.Shape())

	zs := z.Contiguous().Storage().F32()
	dzs := dz.Storage().F32()
	tis := make([]int, b)
	for i := range b {
		tis[i] = int(tg.AtF64(i))
	}
	scale := float32(gv / float64(b))
	gradient := crossEntropyGradScaleF32{
		scale:     scale,
		smoothing: eps,
		uniform:   eps / float32(c),
		zLoss:     zl,
	}
	parallelWork(b, 8*c, func(lo, hi int) {
		//perfscan:ignore PS3044,PS4002 rows write disjoint dz rows; no shared-slot reduction, already parallel | math.Log one-per-row (zl branch); ex
		for i := lo; i < hi; i++ {
			zr := zs[i*c : (i+1)*c : (i+1)*c]
			dr := dzs[i*c : (i+1)*c : (i+1)*c]
			m := rowMaxF32(zr)             // AVX2/NEON SIMD, scalar −Inf-start reduction elsewhere
			sum := vexpRowToF32(dr, zr, m) // dr[j] = exp(z−m), reused as p below
			gradient.apply(dr, tis[i], m, sum)
		}
	})
	return []*tensor.Tensor{dz}, nil
}

type crossEntropyGradScaleF32 struct {
	scale, smoothing, uniform float32
	zLoss                     float64
}

// apply converts exp(logits - max) into the cross-entropy gradient in place.
func (g crossEntropyGradScaleF32) apply(row []float32, target int, maximum, sum float32) {
	inv := 1 / sum
	var lseTerm float32
	if g.zLoss != 0 {
		lseTerm = float32(2 * g.zLoss * (float64(maximum) + math.Log(float64(sum))))
	}
	k1 := inv * g.scale * (1 + lseTerm)
	k2 := g.scale * g.uniform
	axpbRowF32(row, k1, -k2)
	if target >= 0 && target < len(row) {
		row[target] -= g.scale * (1 - g.smoothing)
	}
}

func init() {
	std.add(backend.OpCrossEntropy, tensor.F64, crossEntropyExactCPU)
	std.add(backend.OpCrossEntropyBackward, tensor.F64, crossEntropyBackwardExactCPU)
	if vexpF32Fast {
		std.add(backend.OpCrossEntropy, tensor.F32, crossEntropyKernelCPU)
		std.add(backend.OpCrossEntropyBackward, tensor.F32, crossEntropyBackwardKernelCPU)
	} else {
		std.add(backend.OpCrossEntropy, tensor.F32, crossEntropyExactCPU)
		std.add(backend.OpCrossEntropyBackward, tensor.F32, crossEntropyBackwardExactCPU)
	}
}
