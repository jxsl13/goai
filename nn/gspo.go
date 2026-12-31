package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/policyclip"
	"github.com/jxsl13/goai/tensor"
)

// GSPOOption configures GSPOLoss (functional options, §C12).
type GSPOOption func(*gspoConfig)

type gspoConfig struct{ epsilon float64 }

// WithGSPOClipEpsilon sets the sequence-level clip range ε for the GSPO policy ratio.
//
// In plain terms: like PPO, GSPO refuses to trust a policy update that changed the generation
// probability too much in one step, and clips it back; ε is how much change is tolerated. But
// GSPO clips a LENGTH-NORMALIZED whole-sequence ratio (not per-token), and those ratios sit
// very close to 1, so its ε is far smaller than PPO/GRPO's. Boundary behavior — ε→0 clips
// almost every update (over-conservative, slow learning); too large lets destabilizing jumps
// through. A per-token ε like PPO's 0.2 would be meaningless here.
//
// Default 3e-4 (research-grounded: the GSPO paper's regime — Zheng et al. 2025, Qwen3's RL
// objective, §T549 — orders of magnitude tighter than PPO/GRPO's 0.2 because the sequence
// ratios concentrate near 1).
func WithGSPOClipEpsilon(eps float64) GSPOOption { return func(c *gspoConfig) { c.epsilon = eps } }

// GSPOLoss is the Group Sequence Policy Optimization loss (Zheng et al. 2025,
// arXiv:2507.18071 — the critic-free RL objective behind Qwen3, §T549). It is
// GRPO with the token-level importance ratios replaced by ONE length-normalized
// SEQUENCE likelihood ratio per response,
//
//	s_i  = ( πθ(y_i|x) / π_old(y_i|x) )^(1/|y_i|)
//	loss = −(1/G) Σ_i min(s_i·Â_i, clip(s_i, 1−ε, 1+ε)·Â_i)
//
// which matches the sequence-level reward attribution (the whole response earned
// the reward, not each token independently) and removes GRPO's high-variance
// per-token ratio noise on long responses. logpNew/logpOld are the FLAT [Σ|y_i|]
// concatenations of the G responses' per-token log-probs (TokenLogProbs);
// lengths segments them; advantage is [G] (GroupAdvantage). No KL term — the
// paper drops it. Gradients flow only into logpNew. With every length 1 the loss
// equals GRPOLoss with β=0 at the same clip range. The autograd tape
// copies lengths so the rollout buffer can be reused after this call.
func GSPOLoss(ctx *backend.Context, logpNew, logpOld, advantage *tensor.Tensor, lengths []int, opts ...GSPOOption) (*tensor.Tensor, error) {
	return gspoLoss(ctx, logpNew, logpOld, advantage, gspoAttrs(lengths, opts))
}

func gspoAttrs(lengths []int, opts []GSPOOption) backend.GSPOAttrs {
	cfg := gspoConfig{}
	for _, o := range opts {
		o(&cfg)
	}
	return backend.GSPOAttrs{Epsilon: cfg.epsilon, Lengths: lengths}
}

func gspoLoss(ctx *backend.Context, logpNew, logpOld, advantage *tensor.Tensor, attrs backend.GSPOAttrs) (*tensor.Tensor, error) {
	if len(attrs.Lengths) == 0 {
		return nil, fmt.Errorf("nn: GSPOLoss needs per-sequence lengths")
	}
	//perfscan:ignore PS3038 resource-only, time flat (alloc-only)
	out, err := backend.Execute(ctx, backend.OpGSPO,
		[]*tensor.Tensor{logpNew, logpOld, advantage},
		attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// GSPOLossAndGrad returns the detached [GSPOLoss] and its derivative
// with respect to logpNew. Use the derivative with Tape.BackwardOnceGrad
// to train the upstream policy. Host kernels can share one sequence
// ratio between the loss and all token gradients in the response.
func GSPOLossAndGrad(ctx *backend.Context, logpNew, logpOld, advantage *tensor.Tensor, lengths []int, opts ...GSPOOption) (loss, gradient *tensor.Tensor, err error) {
	if logpNew == nil || logpOld == nil || advantage == nil {
		return nil, nil, fmt.Errorf("nn: missing GSPO operand")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		ctx = ctx.WithBackend(backend.Default())
	}
	attrs := gspoAttrs(lengths, opts)
	if canFuseHost(ctx.WithRecorder(nil), backend.OpGSPO, logpNew.Dtype()) &&
		logpNew.Device().Kind() == tensor.KindCPU && logpOld.Device().Kind() == tensor.KindCPU &&
		advantage.Device().Kind() == tensor.KindCPU {
		return policyclip.Sequence([]*tensor.Tensor{logpNew, logpOld, advantage}, lengths, attrs.WithDefaults().Epsilon, 1, true, true)
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	loss, err = gspoLoss(ctx.WithRecorder(tape), logpNew, logpOld, advantage, attrs)
	if err != nil {
		return nil, nil, err
	}
	if err = tape.BackwardOnce(loss, []*tensor.Tensor{logpNew}); err != nil {
		return nil, nil, err
	}
	return loss, tape.Grad(logpNew), nil
}
