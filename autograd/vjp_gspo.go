package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

// GSPO VJP (§T549): with s_i = exp(mean_t Δ_t) the sequence ratio, every token t of
// sequence i shares the same gradient
//
//	∂loss/∂logπθ_t = −(g/G) · Â_i · s_i / |y_i|     (when the surrogate is live)
//
// and 0 when the min picks the SATURATED clip branch (s_i outside [1−ε,1+ε] and the
// clipped term is smaller) — the same branch convention as the GRPO/PPO VJPs.
// logπ_old and the advantages are rollout-time constants.
func init() {
	RegisterVJP(backend.OpGSPO, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		pa, _ := attrs.(backend.GSPOAttrs)
		_, grad, err := policyclip.Sequence(in, pa.Lengths, pa.WithDefaults().Epsilon, g.AtF64(), false, true)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{grad, nil, nil}, nil
	})
}
