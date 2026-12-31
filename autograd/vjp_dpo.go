package autograd

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// DPO loss VJP (Rafailov et al. 2023, arXiv:2305.18290, Eq. 7). With
// Δᵢ = β·((πcᵢ − rcᵢ) − (πlᵢ − rlᵢ)) and loss = mean_i −log σ(Δᵢ), the gradient
// w.r.t. the policy log-probs is
//
//	∂L/∂πcᵢ = g·(−β/N)·σ(−Δᵢ)
//	∂L/∂πlᵢ = g·(+β/N)·σ(−Δᵢ)
//
// i.e. weighted by σ of the REVERSED margin — largest when the policy wrongly
// prefers the rejected response (matches the paper's ∇θ expansion). The reference
// log-probs (rc, rl) are frozen → nil gradients.
func init() {
	RegisterVJP(backend.OpDPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpDPO, in, attrs, g)
	})
}

// sigmoidStable computes 1/(1+e^{-x}) without overflow for large |x|.
func sigmoidStable(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}
