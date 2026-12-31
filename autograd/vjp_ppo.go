package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

// PPO clipped-surrogate VJP (Schulman et al. 2017, arXiv:1707.06347 Eq. 7). With
// rᵢ = exp(logπθᵢ − logπ_oldᵢ), surr1 = rᵢ·Âᵢ, surr2 = clip(rᵢ,1−ε,1+ε)·Âᵢ, and
// loss = −mean min(surr1, surr2), the gradient into the policy log-probs matches
// PyTorch autodiff of −min(surr1, surr2):
//
//	∂obj/∂logπθᵢ = Âᵢ·rᵢ        if surr1 selected, or surr2 selected & rᵢ ∈ (1−ε,1+ε)
//	             = 0            if surr2 selected & rᵢ clamped (flat clip → no update)
//	∂loss/∂logπθᵢ = g·(−1/N)·∂obj/∂logπθᵢ
//
// logπ_old and Â are rollout-time constants → nil gradients (§R49).
func init() {
	RegisterVJP(backend.OpPPOClip, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		pX, _ := attrs.(backend.PPOClipAttrs)
		eps := pX.WithDefaults().Epsilon
		gNew := policyclip.Gradient(in, eps, 0, g.AtF64())
		return []*tensor.Tensor{gNew, nil, nil}, nil
	})
}
