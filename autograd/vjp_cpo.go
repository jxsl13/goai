package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// CPO VJP — reference-free preference + NLL/BC regularizer over the summed
// chosen/rejected log-probs (Xu et al. 2024, §R121). Scalar loss; gradients flow
// into both policy log-prob vectors.
//
// loss = mean_i( softplus(−z_i) + λ·(−lw_i) ), z_i = β·(lw_i − ll_i). With
// σ(−z) = 1/(1+eᶻ) and ∂softplus(−z)/∂z = −σ(−z):
//
//	∂loss/∂lw = ( −β·σ(−z) − λ ) / N
//	∂loss/∂ll = (  β·σ(−z)     ) / N
func init() {
	RegisterVJP(backend.OpCPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpCPO, in, attrs, g)
	})
}
