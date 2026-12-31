package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

// GRPO VJP (Shao et al. 2024, DeepSeekMath, arXiv:2402.03300 Eqs. 3-4). The loss
// is the PPO clipped surrogate plus a k3 KL-to-reference penalty:
//
//	loss = −mean_i( surrᵢ − β·klᵢ ),  klᵢ = exp(Δᵢ) − Δᵢ − 1,  Δᵢ = logπ_refᵢ − logπθᵢ
//
// The surrogate gradient is exactly PPO's; the k3 term adds ∂klᵢ/∂logπθᵢ =
// 1 − exp(Δᵢ) (since ∂Δᵢ/∂logπθᵢ = −1), so:
//
//	∂loss/∂logπθᵢ = g·( −(1/N)·∂surrᵢ/∂logπθᵢ + (β/N)·(1 − exp(Δᵢ)) )
//
// logπ_old, logπ_ref and Â are rollout-time constants → nil gradients.
func init() {
	RegisterVJP(backend.OpGRPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		pX, _ := attrs.(backend.GRPOAttrs)
		pX = pX.WithDefaults()
		eps := pX.Epsilon
		beta := pX.Beta
		gNew := policyclip.Gradient(in, eps, beta, g.AtF64())
		return []*tensor.Tensor{gNew, nil, nil, nil}, nil
	})
}
