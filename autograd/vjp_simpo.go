package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/preference"
	"github.com/jxsl13/goai/tensor"
)

// SimPO and ORPO VJPs — reference-free preference losses over length-averaged
// chosen/rejected log-probs (Meng et al. 2024 §R71; Hong et al. 2024 §R71). Both
// are scalar losses; gradients flow into the two policy log-prob vectors.
func init() {
	// SimPO: z = β·(avgW − avgL) − γ, loss = mean softplus(−z). With
	// σ(−z) = 1/(1+eᶻ): ∂loss/∂avgW = −β·σ(−z)/N, ∂loss/∂avgL = +β·σ(−z)/N.
	RegisterVJP(backend.OpSimPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpSimPO, in, attrs, g)
	})

	// ORPO: loss = mean( −avgW + λ·softplus(−logOdds) ), logOdds = (avgW−avgL) −
	// (log(1−Pw) − log(1−Pl)), P = exp(avg). With s = σ(−logOdds) and
	// ∂logOdds/∂avgW = 1/(1−Pw), ∂logOdds/∂avgL = −1/(1−Pl):
	//	∂loss/∂avgW = −1 − λ·s/(1−Pw) ,  ∂loss/∂avgL = λ·s/(1−Pl)   (each /N)
	RegisterVJP(backend.OpORPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return preference.Run(backend.OpORPO, in, attrs, g)
	})
}
