package nn

import "github.com/jxsl13/goai/tensor"

// MASImportance estimates the Memory Aware Synapses per-parameter importance (Aljundi, Babiloni,
// Elhoseiny, Rohrbach & Tuytelaars 2018, "Memory Aware Synapses: Learning what (not) to forget",
// ECCV, arXiv:1711.09601, Eq. 2):
//
//	Ω_i = (1/N)·Σ_n |g_i(x_n)| ,   g(x_n) = ∂‖F(x_n;θ)‖₂² / ∂θ
//
// the mean MAGNITUDE (absolute value) of the gradient of the network output's SQUARED L2 norm
// with respect to each parameter. A large Ω_i means small changes to θ_i noticeably change the
// output, so θ_i matters. Unlike EWC's Fisher (nn.EWCFisher — the mean SQUARED gradient of the
// LOG-LIKELIHOOD, which needs labels), MAS is UNSUPERVISED: it looks only at the output, so
// importance can be estimated on unlabeled or even test data, and it takes the L1 (absolute)
// rather than the L2 (square) of the gradient. The resulting Ω plugs into the same quadratic
// anchor as EWC — pass it as the fisher/importance argument of nn.EWCPenalty with the previous
// task's parameters θ* (the surrogate loss L_new + λ·Σ_i Ω_i·(θ_i−θ*_i)²).
//
// gradSamples[n] is the parameter-gradient list of ‖F(x_n)‖₂² for sample n (all samples share the
// parameter layout); the returned importance matches that layout. Each addition uses FP64 arithmetic and rounds
// to the first sample's dtype. This statistic is not differentiable.
func MASImportance(gradSamples [][]*tensor.Tensor) ([]*tensor.Tensor, error) {
	return gradientImportance(gradSamples, "MASImportance", false)
}
