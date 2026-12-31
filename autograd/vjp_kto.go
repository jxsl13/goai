package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// KTO loss VJP (Ethayarajh et al. 2024). With r = β·(logπθ − logπref), detached
// reference point z_ref, and per-example loss λ_D·σ(z_ref−r) (desirable) or
// λ_U·σ(r−z_ref) (undesirable), the gradient into the policy log-probs is
//
//	desirable:   ∂L/∂logπθ = g·(1/N)·(−λ_D·β·s(1−s)),  s = σ(z_ref−r)
//	undesirable: ∂L/∂logπθ = g·(1/N)·( λ_U·β·s(1−s)),  s = σ(r−z_ref)
//
// The reference log-probs, labels, and z_ref are frozen/detached → nil (§R59).
func init() {
	RegisterVJP(backend.OpKTO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpKTO, in, attrs, g)
	})
}
