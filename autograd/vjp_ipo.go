package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// IPO loss VJP (Azar et al. 2023). With hᵢ = (πcᵢ−rcᵢ)−(πlᵢ−rlᵢ) and
// loss = mean_i (hᵢ − 1/(2β))², the gradient into the policy log-probs is
//
//	∂L/∂πcᵢ = g·(2/N)·(hᵢ − 1/(2β))
//	∂L/∂πlᵢ = −g·(2/N)·(hᵢ − 1/(2β))
//
// (h is linear in the policy log-probs, +1 for chosen, −1 for rejected). The
// reference log-probs are frozen → nil gradients (§R58).
func init() {
	RegisterVJP(backend.OpIPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpIPO, in, attrs, g)
	})
}
