package nn

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/jxsl13/goai/tensor"
)

// DARE — Drop And REscale (Yu et al. 2024, arXiv:2311.03099, "Language Models are
// Super Mario", §R124) — sparsifies a fine-tuned model's task vector before
// merging. For the delta δ = θ_ft − θ_base it drops each delta parameter
// independently with probability dropRate (Bernoulli keep-prob 1−dropRate) and
// rescales the survivors by 1/(1−dropRate):
//
//	δ̃ = (m ⊙ δ) / (1 − dropRate),   m_i ~ Bernoulli(1 − dropRate)
//
// The 1/(1−dropRate) rescale makes the sparsified delta unbiased in expectation
// (E[δ̃] = δ), which is why DARE can drop very high fractions (0.9–0.99) with
// little quality loss. DARE returns the processed model θ_base + δ̃, ready to feed
// into a downstream merge — most commonly TIESMerge (DARE-TIES) or a plain
// average of several DARE'd models. Apply it per model independently.
//
// dropRate ∈ [0,1); seed makes the Bernoulli mask deterministic (the mask is
// drawn in flat order over each parameter tensor, tensors in list order). base
// and model are parallel parameter lists with matching shapes/dtypes; neither is
// mutated. dropRate 0 returns model unchanged.
func DARE(base, model []*tensor.Tensor, dropRate float64, seed uint64) ([]*tensor.Tensor, error) {
	if dropRate < 0 || dropRate >= 1 {
		return nil, fmt.Errorf("nn: DARE dropRate must be in [0,1), got %g", dropRate)
	}
	if len(model) != len(base) {
		return nil, fmt.Errorf("nn: DARE model has %d params, base has %d", len(model), len(base))
	}
	for i := range base {
		if !model[i].Shape().Equal(base[i].Shape()) {
			return nil, fmt.Errorf("nn: DARE param %d shape %v != base %v", i, model[i].Shape(), base[i].Shape())
		}
		if model[i].Dtype() != base[i].Dtype() {
			return nil, fmt.Errorf("nn: DARE param %d dtype %v != base %v", i, model[i].Dtype(), base[i].Dtype())
		}
	}

	src := rand.NewPCG(seed, 0xda9e)
	threshold := maskThreshold(dropRate)
	scale := 1 / (1 - dropRate)
	out := make([]*tensor.Tensor, len(base))
	for i, b := range base {
		m := model[i]
		res := tensor.New(b.Dtype(), b.Shape())
		maskRows(src, b.Numel(), func(r *rand.PCG, lo, hi int) {
			var baseBuf, modelBuf, values [stepTile]float64
			var masks [stepTile]uint64
			for start := lo; start < hi; start += stepTile {
				end := min(start+stepTile, hi)
				x := mergeValues(b, start, end, baseBuf[:end-start])
				y := mergeValues(m, start, end, modelBuf[:end-start])
				maskBlock(r, threshold, masks[:end-start])
				for j, bv := range x {
					keep := masks[j]
					// Select positive zero even for a dropped NaN or infinity.
					delta := math.Float64bits((y[j] - bv) * scale)
					values[j] = bv + math.Float64frombits(delta&keep)
				}
				mergeStore(res, start, end, values[:end-start])
			}
		})
		out[i] = res
	}
	return out, nil
}
