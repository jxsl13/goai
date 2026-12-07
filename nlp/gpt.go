package nlp

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// GPT is a decoder-only transformer for inference (§T23), pre-LN architecture
// (GPT-2 style):
//
//	x = tokEmb[tokens] + posEmb[:seq]
//	per block: x += CausalMHA(LN1(x));  x += FFN(LN2(x)) with GELU
//	logits = LNf(x) · Head
type GPT struct {
	Config GPTConfig      // the model hyperparameters
	TokEmb *tensor.Tensor // [vocab, dim]
	PosEmb *tensor.Tensor // [ctx, dim]
	Blocks []*Block       // the stacked transformer blocks
	LNf    *nn.LayerNorm  // final pre-logits LayerNorm
	Head   *tensor.Tensor // [dim, vocab]
	// LayerBackends optionally assigns each transformer block's batched forward
	// execution (Forward/ForwardHidden/ForwardResiduals) to a backend.
	// Set it to [backend.PlanOffload]'s Layers result to spill blocks that exceed
	// device memory onto CPU/ref. nil keeps the historical single-backend path;
	// a non-empty slice must contain exactly one name per block.
	LayerBackends []backend.Name
}

// GPTConfig fixes the model geometry.
type GPTConfig struct {
	Vocab  int     // vocabulary size
	Ctx    int     // max context length
	Dim    int     // embedding width
	Heads  int     // number of attention heads
	Layers int     // number of transformer blocks
	Eps    float64 // LayerNorm epsilon
}

// GPTAdamWConfig configures a stateful GPT training session whose parameters,
// gradients, and AdamW moments all use F32 precision.
type GPTAdamWConfig struct {
	LR          float64 // learning rate applied to the adaptive update and decay
	Beta1       float64 // first-moment exponential decay in [0,1)
	Beta2       float64 // second-moment exponential decay in [0,1)
	Eps         float64 // positive denominator floor outside the square root
	WeightDecay float64 // non-negative decoupled AdamW decay coefficient
}

// DefaultGPTAdamWConfig returns the canonical AdamW beta and epsilon values.
func DefaultGPTAdamWConfig(lr, weightDecay float64) GPTAdamWConfig {
	return GPTAdamWConfig{
		LR: lr, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: weightDecay,
	}
}

// GPTAdamWSession owns optimizer state across fixed-sequence GPT training
// steps. Accelerator implementations may keep parameters and moments resident;
// call Sync before reading model parameters and Close when the session is done.
type GPTAdamWSession struct {
	mu           sync.Mutex
	model        *GPT
	ctx          *backend.Context
	seq          int
	tokenIndices *tensor.Tensor
	resident     backend.GPTAdamWSession
	portable     *nn.AdamF32
	workspace    *gptAdamWWorkspace
	paramIndex   map[*tensor.Tensor]int
	grads        []*tensor.Tensor
	closed       bool
}

// Block is one pre-LN transformer block.
type Block struct {
	LN1, LN2 *nn.LayerNorm  // LN1 pre-attention, LN2 pre-MLP LayerNorm
	Attn     *MHA           // multi-head self-attention
	W1, B1   *tensor.Tensor // FFN up: [dim, 4dim], [4dim]
	W2, B2   *tensor.Tensor // FFN down: [4dim, dim], [dim]
}

// FromSafetensors assembles a GPT from a tensor map using the goai naming
// convention: tok_emb, pos_emb, blocks.{i}.{ln1,ln2}.{gamma,beta},
// blocks.{i}.attn.{wq,wk,wv,wo}, blocks.{i}.ffn.{w1,b1,w2,b2}, lnf.{gamma,beta},
// head. Weight layout is [in,out] (§B19: transpose torch [out,in] on import).
func FromSafetensors(cfg GPTConfig, ts map[string]*tensor.Tensor) (*GPT, error) {
	get := func(name string) (*tensor.Tensor, error) {
		t := ts[name]
		if t == nil {
			return nil, fmt.Errorf("nlp: missing tensor %q", name)
		}
		return t, nil
	}
	tok, err := get("tok_emb")
	if err != nil {
		return nil, err
	}
	pos, err := get("pos_emb")
	if err != nil {
		return nil, err
	}
	g := &GPT{Config: cfg, TokEmb: tok, PosEmb: pos}

	for l := range cfg.Layers {
		p := fmt.Sprintf("blocks.%d.", l)
		names := []string{
			p + "ln1.gamma", p + "ln1.beta",
			p + "attn.wq", p + "attn.wk", p + "attn.wv", p + "attn.wo",
			p + "ln2.gamma", p + "ln2.beta",
			p + "ffn.w1", p + "ffn.b1", p + "ffn.w2", p + "ffn.b2",
		}
		//perfscan:ignore PS3035 GPT weight-name loader loop, one-time construction
		got := make([]*tensor.Tensor, len(names))
		for i, n := range names {
			if got[i], err = get(n); err != nil {
				return nil, err
			}
		}
		attn, err := NewMHA(cfg.Heads, got[2], got[3], got[4], got[5])
		if err != nil {
			return nil, err
		}
		attn.Causal = true
		g.Blocks = append(g.Blocks, &Block{
			LN1:  &nn.LayerNorm{Gamma: got[0], Beta: got[1], Eps: cfg.Eps},
			Attn: attn,
			LN2:  &nn.LayerNorm{Gamma: got[6], Beta: got[7], Eps: cfg.Eps},
			W1:   got[8], B1: got[9], W2: got[10], B2: got[11],
		})
	}
	if lg, err := get("lnf.gamma"); err == nil {
		lb, err2 := get("lnf.beta")
		if err2 != nil {
			return nil, err2
		}
		g.LNf = &nn.LayerNorm{Gamma: lg, Beta: lb, Eps: cfg.Eps}
	} else {
		return nil, err
	}
	if g.Head, err = get("head"); err != nil {
		return nil, err
	}
	return g, nil
}

func exec1(ctx *backend.Context, op backend.Op, attrs backend.Attrs, ins ...*tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, ins, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// ins2Pool reuses the 2-element input slice backend.Execute takes, for 2-input ops on
// the INFERENCE decode/prefill hot path (T960). backend.Execute retains its inputs slice
// ONLY through ctx.Recorder.Record (execute.go), which fires only when a tape is attached;
// with a nil Recorder — every DecodeStep/Prefill context is inference-only — the slice is
// dead the instant Execute returns, so it goes straight back to the pool.
var ins2Pool = sync.Pool{New: func() any { s := make([]*tensor.Tensor, 2); return &s }}

// exec2 runs a 2-input op, reusing a pooled input slice when the context is NOT recording.
// Under a recorder it defers to exec1's fresh slice, because Record stores that exact slice
// in the tape node and a pooled one would be overwritten by the next op (a training-only
// correctness trap the guard closes). project — 4 calls per layer per token, shared by every
// model — is the hot caller, so one change speeds every decode.
func exec2(ctx *backend.Context, op backend.Op, attrs backend.Attrs, a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx.Recorder != nil {
		return exec1(ctx, op, attrs, a, b)
	}
	sp := ins2Pool.Get().(*[]*tensor.Tensor)
	s := *sp
	s[0], s[1] = a, b
	out, err := backend.Execute(ctx, op, s, attrs)
	s[0], s[1] = nil, nil // don't pin the input tensors alive in the pool
	ins2Pool.Put(sp)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// ins1Pool / ins3Pool are the 1- and 3-input siblings of ins2Pool for the same
// inference hot path (T962): RoPE is a single-input op (2 per layer per token) and MHA
// a 3-input op (1 per layer). Same recorder-guarded reuse — pool only when nothing is
// taping, so backend.Execute never keeps the slice past the call.
var (
	ins1Pool = sync.Pool{New: func() any { s := make([]*tensor.Tensor, 1); return &s }}
	ins3Pool = sync.Pool{New: func() any { s := make([]*tensor.Tensor, 3); return &s }}
	// ins4Pool serves the masked-attention ops, which take query, key, value and a mask or
	// relative-position bias. Without a 4-input sibling those five call sites were the only
	// per-iteration variadic allocations in this family that PS6017 could not see — it reports
	// a variadic call only when a non-variadic sibling of that arity exists, so the gap was in
	// the helper set, not in the check.
	ins4Pool = sync.Pool{New: func() any { s := make([]*tensor.Tensor, 4); return &s }}
)

// exec1a runs a 1-input op with a pooled input slice when not recording (RoPE). See exec2.
func exec1a(ctx *backend.Context, op backend.Op, attrs backend.Attrs, a *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx.Recorder != nil {
		return exec1(ctx, op, attrs, a)
	}
	sp := ins1Pool.Get().(*[]*tensor.Tensor)
	s := *sp
	s[0] = a
	out, err := backend.Execute(ctx, op, s, attrs)
	s[0] = nil
	ins1Pool.Put(sp)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// exec3 runs a 3-input op with a pooled input slice when not recording (MHA q,k,v). See exec2.
func exec3(ctx *backend.Context, op backend.Op, attrs backend.Attrs, a, b, c *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx.Recorder != nil {
		return exec1(ctx, op, attrs, a, b, c)
	}
	sp := ins3Pool.Get().(*[]*tensor.Tensor)
	s := *sp
	s[0], s[1], s[2] = a, b, c
	out, err := backend.Execute(ctx, op, s, attrs)
	s[0], s[1], s[2] = nil, nil, nil
	ins3Pool.Put(sp)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// exec4 is the 4-input sibling, for the masked-attention ops that take query, key, value and
// a mask or relative-position bias. Same contract as exec2/exec3: under a recorder it defers
// to the variadic form so the tape sees a slice it may retain, and otherwise it borrows a
// pooled 4-element slice, nils the entries before returning it, and calls the identical
// backend.Execute. Bit-identical by construction — only the provenance of the input slice
// changes.
func exec4(ctx *backend.Context, op backend.Op, attrs backend.Attrs, a, b, c, d *tensor.Tensor) (*tensor.Tensor, error) {
	if ctx.Recorder != nil {
		return exec1(ctx, op, attrs, a, b, c, d)
	}
	sp := ins4Pool.Get().(*[]*tensor.Tensor)
	s := *sp
	s[0], s[1], s[2], s[3] = a, b, c, d
	out, err := backend.Execute(ctx, op, s, attrs)
	s[0], s[1], s[2], s[3] = nil, nil, nil, nil
	ins4Pool.Put(sp)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// Embed gathers token+position embeddings for the prompt through the dispatch,
// so gradients flow to TokEmb/PosEmb (differentiable, §T34): x = Embed(TokEmb,
// tokens) + Embed(PosEmb, 0..seq−1).
func (g *GPT) Embed(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	seq := len(tokens)
	if seq == 0 || seq > g.Config.Ctx {
		return nil, fmt.Errorf("nlp: prompt length %d outside (0,%d]", seq, g.Config.Ctx)
	}
	for _, t := range tokens {
		if t < 0 || t >= g.Config.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", t, g.Config.Vocab)
		}
	}
	tokIdx := tensor.New(g.TokEmb.Dtype(), tensor.Shape{seq})
	posIdx := tensor.New(g.PosEmb.Dtype(), tensor.Shape{seq})
	for i, t := range tokens {
		tokIdx.SetF64(float64(t), i)
		posIdx.SetF64(float64(i), i)
	}
	et, err := exec1(ctx, backend.OpEmbed, nil, g.TokEmb, tokIdx)
	if err != nil {
		return nil, err
	}
	ep, err := exec1(ctx, backend.OpEmbed, nil, g.PosEmb, posIdx)
	if err != nil {
		return nil, err
	}
	return exec2(ctx, backend.OpAdd, nil, et, ep)
}

// Params returns every trainable tensor (token/pos embeddings, all block
// weights, final LN, and the LM head) for optimizers.
func (g *GPT) Params() []*tensor.Tensor {
	ps := []*tensor.Tensor{g.TokEmb, g.PosEmb}
	for _, b := range g.Blocks {
		ps = append(ps,
			b.LN1.Gamma, b.LN1.Beta,
			b.Attn.Wq, b.Attn.Wk, b.Attn.Wv, b.Attn.Wo,
			b.LN2.Gamma, b.LN2.Beta,
			b.W1, b.B1, b.W2, b.B2,
		)
	}
	ps = append(ps, g.LNf.Gamma, g.LNf.Beta, g.Head)
	return ps
}

// gptLossAndGradBackend is an optional whole-objective capability. Returning
// supported=false asks LossAndGrad to execute its portable tape fallback;
// supported=true with an error reports an attempted accelerator failure.
type gptLossAndGradBackend interface {
	GPTLossAndGradF32(inputs []*tensor.Tensor, attrs backend.GPTLossAndGradAttrs) (
		loss *tensor.Tensor, grads []*tensor.Tensor, supported bool, err error)
}

type gptAdamWSessionBackend interface {
	NewGPTAdamWSessionF32(params []*tensor.Tensor, attrs backend.GPTLossAndGradAttrs, optim backend.GPTAdamWAttrs) (
		session backend.GPTAdamWSession, supported bool, err error)
}

// NewAdamWSession creates a fixed-sequence F32 AdamW training session. The
// portable implementation evaluates LossAndGrad then updates F32 moment state;
// capable backends may retain every large tensor across calls. A session owns
// exclusive mutation of model parameters until Close returns.
func (g *GPT) NewAdamWSession(ctx *backend.Context, seq int, config GPTAdamWConfig) (*GPTAdamWSession, error) {
	if g == nil {
		return nil, fmt.Errorf("nlp: GPT.NewAdamWSession called on nil model")
	}
	if seq <= 0 || seq > g.Config.Ctx {
		return nil, fmt.Errorf("nlp: GPT AdamW sequence length %d outside (0,%d]", seq, g.Config.Ctx)
	}
	if err := validateGPTAdamWConfig(config); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, fmt.Errorf("nlp: GPT AdamW session needs a context backend")
	}
	params := g.Params()
	for i, parameter := range params {
		if parameter == nil || parameter.Dtype() != tensor.F32 || !parameter.IsContiguous() || parameter.Offset() != 0 {
			return nil, fmt.Errorf("nlp: GPT AdamW parameter %d requires contiguous offset-zero F32 storage", i)
		}
	}
	s := &GPTAdamWSession{
		model: g, ctx: ctx, seq: seq,
		tokenIndices: tensor.New(tensor.F32, tensor.Shape{seq}),
		paramIndex:   make(map[*tensor.Tensor]int, len(params)),
		grads:        make([]*tensor.Tensor, len(params)),
	}
	for i, parameter := range params {
		s.paramIndex[parameter] = i
	}
	optim := backend.GPTAdamWAttrs{
		LR: config.LR, Beta1: config.Beta1, Beta2: config.Beta2,
		Eps: config.Eps, WeightDecay: config.WeightDecay,
	}
	if accelerated, ok := ctx.Backend.(gptAdamWSessionBackend); ok && ctx.Recorder == nil {
		targets := tensor.New(tensor.F32, tensor.Shape{seq})
		if attrs, eligible := g.lossAndGradAttrs(make([]int, seq), targets); eligible {
			resident, supported, err := accelerated.NewGPTAdamWSessionF32(params, attrs, optim)
			if supported {
				if err != nil {
					return nil, err
				}
				if resident == nil {
					return nil, fmt.Errorf("nlp: GPT AdamW backend returned a nil resident session")
				}
				s.resident = resident
				return s, nil
			}
		}
	}
	if seq >= 128 && len(g.LayerBackends) == 0 && ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		if provider, ok := ctx.Backend.(gptAdamWWorkspaceProvider); ok {
			workspace := new(gptAdamWWorkspace)
			if b := provider.GPTAdamWWorkspaceBackend(workspace); b != nil {
				workspace.ctx = ctx.WithBackend(b)
				s.workspace = workspace
			}
		}
	}
	s.portable = nn.NewAdamWF32(params, config.LR, config.WeightDecay)
	s.portable.Beta1, s.portable.Beta2, s.portable.Eps = config.Beta1, config.Beta2, config.Eps
	return s, nil
}

func validateGPTAdamWConfig(config GPTAdamWConfig) error {
	finite := func(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }
	if !finite(config.LR) || config.LR <= 0 {
		return fmt.Errorf("nlp: GPT AdamW learning rate must be finite and positive")
	}
	if !finite(config.Beta1) || config.Beta1 < 0 || config.Beta1 >= 1 ||
		!finite(config.Beta2) || config.Beta2 < 0 || config.Beta2 >= 1 {
		return fmt.Errorf("nlp: GPT AdamW betas must be finite and in [0,1)")
	}
	if !finite(config.Eps) || config.Eps <= 0 {
		return fmt.Errorf("nlp: GPT AdamW epsilon must be finite and positive")
	}
	if !finite(config.WeightDecay) || config.WeightDecay < 0 {
		return fmt.Errorf("nlp: GPT AdamW weight decay must be finite and non-negative")
	}
	return nil
}

// Step evaluates one mean-cross-entropy objective and applies one AdamW update.
// Its returned scalar loss is materialized on the host; resident parameters are
// not copied back until Sync or Close.
func (s *GPTAdamWSession) Step(tokens []int, targets *tensor.Tensor) (*tensor.Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("nlp: nil GPT AdamW session")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, fmt.Errorf("nlp: GPT AdamW session is closed")
	}
	if err := s.validateInputs(tokens, targets); err != nil {
		return nil, err
	}
	if s.resident != nil {
		values := s.tokenIndices.Storage().F32()
		for i, token := range tokens {
			values[i] = float32(token)
		}
		return s.resident.Step(s.tokenIndices, targets)
	}
	ctx := s.ctx
	if s.workspace != nil {
		ctx = s.workspace.ctx
		defer s.workspace.reset()
	}
	loss, grads, err := s.model.LossAndGrad(ctx, tokens, targets)
	if err != nil {
		return nil, err
	}
	copy(s.grads, grads)
	defer clear(s.grads)
	if err := s.portable.Step(func(parameter *tensor.Tensor) *tensor.Tensor {
		return s.grads[s.paramIndex[parameter]]
	}); err != nil {
		return nil, err
	}
	if s.workspace != nil {
		owned := tensor.New(tensor.F32, loss.Shape())
		owned.Storage().F32()[0] = loss.Storage().F32()[loss.Offset()]
		loss = owned
	}
	return loss, nil
}

func (s *GPTAdamWSession) validateInputs(tokens []int, targets *tensor.Tensor) error {
	if len(tokens) != s.seq {
		return fmt.Errorf("nlp: GPT AdamW session needs %d tokens, got %d", s.seq, len(tokens))
	}
	for _, token := range tokens {
		if token < 0 || token >= s.model.Config.Vocab {
			return fmt.Errorf("nlp: GPT AdamW token %d outside vocab %d", token, s.model.Config.Vocab)
		}
	}
	if targets == nil || targets.Dtype() != tensor.F32 || targets.Ndim() != 1 ||
		targets.Shape()[0] != s.seq || !targets.IsContiguous() || targets.Offset() != 0 {
		return fmt.Errorf("nlp: GPT AdamW targets must be contiguous offset-zero F32 [%d]", s.seq)
	}
	for _, value := range targets.Storage().F32() {
		target := int(value)
		if value != float32(target) || target < 0 || target >= s.model.Config.Vocab {
			return fmt.Errorf("nlp: GPT AdamW target %v outside vocab %d", value, s.model.Config.Vocab)
		}
	}
	return nil
}

// Sync copies resident parameters into the model. It is a no-op for the
// portable session, whose parameters are already host-visible and current.
func (s *GPTAdamWSession) Sync() error {
	if s == nil {
		return fmt.Errorf("nlp: nil GPT AdamW session")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return fmt.Errorf("nlp: GPT AdamW session is closed")
	}
	if s.resident == nil {
		return nil
	}
	return s.resident.Sync(s.model.Params())
}

// Close synchronizes the final parameter state and releases backend resources.
// It is safe to call more than once.
func (s *GPTAdamWSession) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	s.workspace = nil
	if s.resident == nil {
		return nil
	}
	syncErr := s.resident.Sync(s.model.Params())
	closeErr := s.resident.Close()
	return errors.Join(syncErr, closeErr)
}

// LossAndGrad evaluates mean hard-label cross-entropy and returns gradients in
// exactly the same order as Params. The method owns a private tape, so it is an
// eager objective boundary even when ctx already carries a recorder.
func (g *GPT) LossAndGrad(ctx *backend.Context, tokens []int, targets *tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, error) {
	return g.lossAndGrad(ctx, tokens, targets, 0)
}

// LossAndGradWithAttentionCache is LossAndGrad with a budget for retaining
// forward attention probabilities on supported backends. maxBytes bounds the
// capacity of the retained probability buffers, independent of other training
// storage. If only part of a causal layer fits, supported backends can retain
// its final query rows. A zero budget or unsupported configuration uses
// ordinary recomputation.
func (g *GPT) LossAndGradWithAttentionCache(ctx *backend.Context, tokens []int, targets *tensor.Tensor, maxBytes int) (*tensor.Tensor, []*tensor.Tensor, error) {
	if maxBytes < 0 {
		return nil, nil, fmt.Errorf("nlp: GPT attention cache budget must be non-negative")
	}
	return g.lossAndGrad(ctx, tokens, targets, maxBytes)
}

func (g *GPT) lossAndGrad(ctx *backend.Context, tokens []int, targets *tensor.Tensor, attentionBytes int) (*tensor.Tensor, []*tensor.Tensor, error) {
	if g == nil {
		return nil, nil, fmt.Errorf("nlp: GPT.LossAndGrad called on nil model")
	}
	if targets == nil {
		return nil, nil, fmt.Errorf("nlp: GPT.LossAndGrad needs non-nil targets")
	}
	if len(tokens) == 0 || len(tokens) > g.Config.Ctx {
		return nil, nil, fmt.Errorf("nlp: GPT.LossAndGrad token count %d outside (0,%d]", len(tokens), g.Config.Ctx)
	}
	for _, token := range tokens {
		if token < 0 || token >= g.Config.Vocab {
			return nil, nil, fmt.Errorf("nlp: GPT.LossAndGrad token %d outside vocab %d", token, g.Config.Vocab)
		}
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, nil, fmt.Errorf("nlp: GPT.LossAndGrad needs a context backend")
	}

	if ctx.Recorder == nil {
		if accelerated, ok := ctx.Backend.(gptLossAndGradBackend); ok {
			if attrs, eligible := g.lossAndGradAttrs(tokens, targets); eligible {
				tokenIndices := tensor.New(tensor.F32, tensor.Shape{len(tokens)})
				for i, token := range tokens {
					tokenIndices.SetF64(float64(token), i)
				}
				params := g.Params()
				inputs := make([]*tensor.Tensor, 0, 2+len(params))
				inputs = append(inputs, tokenIndices, targets)
				inputs = append(inputs, params...)
				loss, grads, supported, err := accelerated.GPTLossAndGradF32(inputs, attrs)
				if supported {
					if err != nil {
						return nil, nil, err
					}
					if loss == nil || len(grads) != len(params) {
						return nil, nil, fmt.Errorf("nlp: GPT loss-and-gradient backend returned %d gradients for %d parameters", len(grads), len(params))
					}
					return loss, grads, nil
				}
			}
		}
	}

	hasF32AttentionScope := false
	if attentionBytes > 0 && ctx.Recorder == nil && len(g.LayerBackends) == 0 && !ctx.HasOpBackendOverrides() &&
		g.Config.Heads > 0 && g.TokEmb != nil {
		switch g.TokEmb.Dtype() {
		case tensor.F32:
			if provider, ok := ctx.Backend.(interface {
				GPTAttentionScope(*backend.Context, int, int) (backend.Backend, func())
			}); ok && g.Config.Dim/g.Config.Heads == 64 {
				if scoped, close := provider.GPTAttentionScope(ctx, len(tokens), attentionBytes); scoped != nil {
					defer close()
					ctx = ctx.WithBackend(scoped)
					hasF32AttentionScope = true
				}
			}
		case tensor.F64:
			if provider, ok := ctx.Backend.(interface {
				GPTAttentionScopeF64(*backend.Context, int, int) (backend.Backend, func())
			}); ok {
				if scoped, close := provider.GPTAttentionScopeF64(ctx, len(tokens), attentionBytes); scoped != nil {
					defer close()
					ctx = ctx.WithBackend(scoped)
				}
			}
		}
	}
	// Reuse the large projection buffers where it reduces peak training
	// memory. Short contexts keep the ordinary bias dispatch.
	const minProjectionReuseTokens = 512
	reuseProjection := false
	if len(tokens) >= minProjectionReuseTokens && len(g.LayerBackends) == 0 {
		if provider, ok := ctx.Backend.(interface {
			GPTCanReusePrivateBuffers(*backend.Context) bool
		}); ok {
			reuseProjection = provider.GPTCanReusePrivateBuffers(ctx)
		}
	}
	tape := autograd.NewTapeOn(ctx.Backend)
	recording := ctx.WithRecorder(tape)
	logits, err := g.forward(recording, tokens, reuseProjection)
	if err != nil {
		return nil, nil, err
	}
	params := g.Params()
	var loss *tensor.Tensor
	if ctx.Recorder == nil && len(g.LayerBackends) == 0 && !ctx.HasOpBackendOverrides() {
		if fused, ok := ctx.Backend.(interface {
			GPTCrossEntropyGradIntoLogits(*backend.Context, *tensor.Tensor, *tensor.Tensor) *tensor.Tensor
		}); ok {
			// The recorded final MatMul's gradient uses its inputs, not its
			// output values. These logits have no other consumer.
			loss = fused.GPTCrossEntropyGradIntoLogits(ctx, logits, targets)
		}
	}
	if loss != nil {
		err = tape.BackwardOnceGrad(logits, logits, params)
	} else {
		loss, err = nn.CrossEntropy(recording, logits, targets)
		if err != nil {
			return nil, nil, err
		}
		needsFullTape := hasF32AttentionScope
		if scope, ok := ctx.Backend.(interface{ UsesHeapAttentionStorage() bool }); hasF32AttentionScope && ok {
			needsFullTape = scope.UsesHeapAttentionStorage()
		}
		if needsFullTape {
			err = tape.Backward(loss)
		} else {
			err = tape.BackwardOnce(loss, params)
		}
	}
	if err != nil {
		return nil, nil, err
	}
	grads := make([]*tensor.Tensor, len(params))
	for i, parameter := range params {
		grads[i] = tape.Grad(parameter)
		if grads[i] == nil {
			return nil, nil, fmt.Errorf("nlp: GPT parameter %d has no gradient", i)
		}
	}
	return loss, grads, nil
}

func (g *GPT) lossAndGradAttrs(tokens []int, targets *tensor.Tensor) (backend.GPTLossAndGradAttrs, bool) {
	if targets.Dtype() != tensor.F32 || targets.Ndim() != 1 || targets.Shape()[0] != len(tokens) ||
		len(g.LayerBackends) != 0 || len(g.Blocks) == 0 || len(g.Blocks) > 8 ||
		g.TokEmb == nil || g.PosEmb == nil || g.LNf == nil || g.LNf.Gamma == nil ||
		g.LNf.Beta == nil || g.Head == nil || g.TokEmb.Ndim() != 2 ||
		g.PosEmb.Ndim() != 2 || g.Head.Ndim() != 2 {
		return backend.GPTLossAndGradAttrs{}, false
	}
	dim, vocab, seq := g.Config.Dim, g.Config.Vocab, len(tokens)
	if dim <= 0 || vocab <= 0 || g.Config.Ctx < seq || g.Config.Heads <= 0 || dim%g.Config.Heads != 0 ||
		!g.TokEmb.Shape().Equal(tensor.Shape{vocab, dim}) ||
		!g.PosEmb.Shape().Equal(tensor.Shape{g.Config.Ctx, dim}) ||
		!g.Head.Shape().Equal(tensor.Shape{dim, vocab}) ||
		g.LNf.Gamma.Ndim() != 1 || g.LNf.Gamma.Shape()[0] != dim ||
		g.LNf.Beta.Ndim() != 1 || g.LNf.Beta.Shape()[0] != dim {
		return backend.GPTLossAndGradAttrs{}, false
	}
	first := g.Blocks[0]
	if first == nil || first.LN1 == nil || first.LN2 == nil || first.W1 == nil || first.W1.Ndim() != 2 {
		return backend.GPTLossAndGradAttrs{}, false
	}
	hidden := first.W1.Shape()[1]
	eps1, eps2 := first.LN1.Eps, first.LN2.Eps
	for _, block := range g.Blocks {
		if !eligibleGPTLossAndGradBlock(block, dim, hidden, g.Config.Heads, eps1, eps2) {
			return backend.GPTLossAndGradAttrs{}, false
		}
	}
	for _, eps := range []float64{eps1, eps2, g.LNf.Eps} {
		if eps <= 0 || math.IsNaN(eps) || math.IsInf(eps, 0) {
			return backend.GPTLossAndGradAttrs{}, false
		}
	}
	return backend.GPTLossAndGradAttrs{
		Depth: len(g.Blocks), Seq: seq, Ctx: g.Config.Ctx, Vocab: vocab,
		Dim: dim, Hidden: hidden, Heads: g.Config.Heads,
		Eps1: eps1, Eps2: eps2, FinalEps: g.LNf.Eps,
	}, true
}

func eligibleGPTLossAndGradBlock(block *Block, dim, hidden, heads int, eps1, eps2 float64) bool {
	if block == nil || block.LN1 == nil || block.LN2 == nil || block.Attn == nil ||
		block.W1 == nil || block.B1 == nil || block.W2 == nil || block.B2 == nil ||
		block.LN1.Eps != eps1 || block.LN2.Eps != eps2 || block.Attn.Heads != heads ||
		!block.Attn.Causal || block.Attn.Mask != nil {
		return false
	}
	for _, name := range []string{"q", "k", "v", "o"} {
		if block.Attn.LoRA[name] != nil || block.Attn.Bias[name] != nil {
			return false
		}
	}
	for _, value := range []*tensor.Tensor{
		block.LN1.Gamma, block.LN1.Beta, block.Attn.Wq, block.Attn.Wk,
		block.Attn.Wv, block.Attn.Wo, block.LN2.Gamma, block.LN2.Beta,
		block.W1, block.B1, block.W2, block.B2,
	} {
		if value == nil {
			return false
		}
	}
	return block.W1.Shape().Equal(tensor.Shape{dim, hidden}) &&
		block.B1.Shape().Equal(tensor.Shape{hidden}) &&
		block.W2.Shape().Equal(tensor.Shape{hidden, dim}) &&
		block.B2.Shape().Equal(tensor.Shape{dim})
}

// Safetensors returns the model's parameters under the FromSafetensors naming
// convention — the exact inverse of FromSafetensors — so a trained model can be
// checkpointed with safetensors.Save/SaveFile and reloaded bit-identically. The
// map holds the model's LIVE tensors (no copy): serialize before mutating.
func (g *GPT) Safetensors() map[string]*tensor.Tensor {
	ts := map[string]*tensor.Tensor{
		"tok_emb":   g.TokEmb,
		"pos_emb":   g.PosEmb,
		"lnf.gamma": g.LNf.Gamma,
		"lnf.beta":  g.LNf.Beta,
		"head":      g.Head,
	}
	for l, b := range g.Blocks {
		p := fmt.Sprintf("blocks.%d.", l)
		ts[p+"ln1.gamma"] = b.LN1.Gamma
		ts[p+"ln1.beta"] = b.LN1.Beta
		ts[p+"attn.wq"] = b.Attn.Wq
		ts[p+"attn.wk"] = b.Attn.Wk
		ts[p+"attn.wv"] = b.Attn.Wv
		ts[p+"attn.wo"] = b.Attn.Wo
		ts[p+"ln2.gamma"] = b.LN2.Gamma
		ts[p+"ln2.beta"] = b.LN2.Beta
		ts[p+"ffn.w1"] = b.W1
		ts[p+"ffn.b1"] = b.B1
		ts[p+"ffn.w2"] = b.W2
		ts[p+"ffn.b2"] = b.B2
	}
	return ts
}

// Forward computes logits [seq, vocab] for the prompt tokens.
func (g *GPT) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	return g.forward(ctx, tokens, false)
}

func (g *GPT) forward(ctx *backend.Context, tokens []int, reuseProjection bool) (*tensor.Tensor, error) {
	x, err := g.Embed(ctx, tokens)
	if err != nil {
		return nil, err
	}
	return g.forwardFromEmbed(ctx, x, reuseProjection)
}

// ForwardExit computes early-exit logits after the zero-based transformer block
// exitLayer. It executes only blocks 0 through exitLayer, then applies the model's
// shared final LayerNorm and LM head. LayerSkip-style checkpoints train that shared
// exit to make intermediate predictions useful; an ordinary GPT is valid input but
// may produce poor draft acceptance. Choosing the final block is bit-identical to
// [GPT.Forward].
//
// Unlike [GPT.ForwardEarlyExit], this method stops the block stack at the requested
// layer instead of also completing the mature forward. It is therefore the cheap
// draft primitive for [SelfSpeculativeDecode].
func (g *GPT) ForwardExit(ctx *backend.Context, tokens []int, exitLayer int) (*tensor.Tensor, error) {
	if g == nil {
		return nil, fmt.Errorf("nlp: ForwardExit needs a model")
	}
	if exitLayer < 0 || exitLayer >= len(g.Blocks) {
		return nil, fmt.Errorf("nlp: ForwardExit exitLayer %d outside [0,%d)", exitLayer, len(g.Blocks))
	}
	if err := validateLayerBackends(g.LayerBackends, len(g.Blocks)); err != nil {
		return nil, err
	}
	x, err := g.Embed(ctx, tokens)
	if err != nil {
		return nil, err
	}
	for layer := 0; layer <= exitLayer; layer++ {
		if x, err = g.forwardBlock(ctx, x, layer, false); err != nil {
			return nil, err
		}
	}
	return g.Unembed(ctx, x)
}

// ForwardFromEmbed runs the transformer blocks and LM head on a precomputed embedding
// x [seq, dim], returning logits [seq, vocab]. Splitting the embedding step out lets a
// training loop inject NEFTune noise (nn.NEFTune) between the embedding and the blocks.
func (g *GPT) ForwardFromEmbed(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return g.forwardFromEmbed(ctx, x, false)
}

func (g *GPT) forwardFromEmbed(ctx *backend.Context, x *tensor.Tensor, reuseProjection bool) (*tensor.Tensor, error) {
	h, err := g.hiddenFromEmbedCapture(ctx, x, nil, reuseProjection)
	if err != nil {
		return nil, err
	}
	return exec1(ctx, backend.OpMatMul, nil, h, g.Head)
}

// ForwardHidden returns the final hidden states [seq, dim] — the residual stream after
// all blocks and the final LayerNorm, i.e. Forward WITHOUT the LM head (§T443). This is
// the representation auxiliary decoding heads attach to (Medusa, early-exit probes):
// Forward(tokens) ≡ ForwardHidden(tokens)·Head.
func (g *GPT) ForwardHidden(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	x, err := g.Embed(ctx, tokens)
	if err != nil {
		return nil, err
	}
	return g.hiddenFromEmbed(ctx, x)
}

// hiddenFromEmbed is the shared block stack + final LayerNorm.
func (g *GPT) hiddenFromEmbed(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return g.hiddenFromEmbedCapture(ctx, x, nil, false)
}

// ForwardResiduals is Forward's residual-stream observer (§T810, the J-lens
// foundation §R250): it runs the full block stack and hands every residual-stream
// snapshot h_l [seq, dim] to capture — layer 0 is the post-embedding block input
// h_0 (token+position embedding), layer l ∈ 1..Layers the residual AFTER block l
// (PRE final LayerNorm), so a non-nil capture fires Layers+1 times in order. The
// returned tensor is the post-LNf hidden states, identical to ForwardHidden. The
// tensors handed to capture are the LIVE ones the ongoing forward consumes:
// observers must not mutate them (a test-only injector may, on an eager backend,
// at its own risk). A nil capture records exactly the same ops as ForwardHidden —
// byte-identical, same discipline as Llama's KV tap (§T810).
func (g *GPT) ForwardResiduals(ctx *backend.Context, tokens []int, capture ResidualCapture) (*tensor.Tensor, error) {
	x, err := g.Embed(ctx, tokens)
	if err != nil {
		return nil, err
	}
	return g.hiddenFromEmbedCapture(ctx, x, capture, false)
}

// Unembed maps residual-stream rows h [n, dim] to logits [n, vocab] through the
// model's final LayerNorm and LM head — the [LensReadoutModel] seam (§T812):
// Unembed applied to the pre-LNf residual reproduces Forward's logits exactly,
// and the J-lens borrows it to decode transported activations with the model's
// own head.
func (g *GPT) Unembed(ctx *backend.Context, h *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := g.LNf.Forward(ctx, h)
	if err != nil {
		return nil, err
	}
	return exec1(ctx, backend.OpMatMul, nil, x, g.Head)
}

// hiddenFromEmbedCapture is hiddenFromEmbed with an optional residual-stream tap
// (the GPT sibling of Llama.hiddenFromEmbedTaps). The tap is a pure observer: a
// nil capture is byte-identical to the historical hiddenFromEmbed.
func (g *GPT) hiddenFromEmbedCapture(ctx *backend.Context, x *tensor.Tensor, capture ResidualCapture, reuseProjection bool) (*tensor.Tensor, error) {
	if err := validateLayerBackends(g.LayerBackends, len(g.Blocks)); err != nil {
		return nil, err
	}
	if capture != nil {
		capture(0, x) // h_0: the post-embedding input to block 0
	}
	for l := range g.Blocks {
		var err error
		if x, err = g.forwardBlock(ctx, x, l, reuseProjection); err != nil {
			return nil, err
		}
		if capture != nil {
			capture(l+1, x) // h_{l+1}: the residual stream after block l
		}
	}
	var err error
	if x, err = g.LNf.Forward(ctx, x); err != nil {
		return nil, err
	}
	return x, nil
}

// forwardBlock applies one GPT block through its configured layer backend. Keeping
// this step shared makes the normal full stack and bounded early-exit execution use
// exactly the same operator order.
func (g *GPT) forwardBlock(ctx *backend.Context, x *tensor.Tensor, layer int, reuseProjection bool) (*tensor.Tensor, error) {
	b := g.Blocks[layer]
	layerCtx := contextForLayer(ctx, g.LayerBackends, layer)

	// attention sublayer: x += Attn(LN1(x))
	h, err := b.LN1.Forward(layerCtx, x)
	if err != nil {
		return nil, err
	}
	if h, err = b.Attn.Forward(layerCtx, h); err != nil {
		return nil, err
	}
	// The ordinary output projection ends in MatMul or AddBias. Neither
	// gradient rule reads its output values.
	if x, err = gptResidualAdd(layerCtx, x, h, reuseProjection && b.Attn.LoRA["o"] == nil); err != nil {
		return nil, err
	}

	// FFN sublayer: x += W2·gelu(W1·LN2(x)+b1)+b2
	if h, err = b.LN2.Forward(layerCtx, x); err != nil {
		return nil, err
	}
	if h, err = exec1(layerCtx, backend.OpMatMul, nil, h, b.W1); err != nil {
		return nil, err
	}
	if h, err = gptProjectionBias(layerCtx, h, b.B1, reuseProjection); err != nil {
		return nil, err
	}
	if h, err = exec1a(layerCtx, backend.OpGELU, nil, h); err != nil {
		return nil, err
	}
	if h, err = exec1(layerCtx, backend.OpMatMul, nil, h, b.W2); err != nil {
		return nil, err
	}
	if h, err = gptProjectionBias(layerCtx, h, b.B2, reuseProjection); err != nil {
		return nil, err
	}
	return gptResidualAdd(layerCtx, x, h, reuseProjection)
}

// The private projection's MatMul VJP uses its inputs. Give the biased
// result a distinct tensor identity for the tape while sharing its storage.
func gptProjectionBias(ctx *backend.Context, h, bias *tensor.Tensor, reuse bool) (*tensor.Tensor, error) {
	if !reuse || (h.Dtype() != tensor.F32 && h.Dtype() != tensor.F64) {
		return exec1(ctx, backend.OpAddBias, nil, h, bias)
	}
	out, err := h.Reshape(h.Shape())
	if err != nil {
		return exec1(ctx, backend.OpAddBias, nil, h, bias)
	}
	if err := backend.ExecuteInto(ctx, backend.OpAddBias, []*tensor.Tensor{h, bias}, []*tensor.Tensor{out}, nil); err != nil {
		return nil, err
	}
	return out, nil
}

// Keep the residual input intact for the rest of the tape.
func gptResidualAdd(ctx *backend.Context, residual, projection *tensor.Tensor, reuse bool) (*tensor.Tensor, error) {
	if !reuse || (projection.Dtype() != tensor.F32 && projection.Dtype() != tensor.F64) ||
		!residual.Shape().Equal(projection.Shape()) || residual.Storage() == projection.Storage() {
		return exec2(ctx, backend.OpAdd, nil, residual, projection)
	}
	out, err := projection.Reshape(projection.Shape())
	if err != nil {
		return exec2(ctx, backend.OpAdd, nil, residual, projection)
	}
	if err := backend.ExecuteInto(ctx, backend.OpAdd, []*tensor.Tensor{residual, projection}, []*tensor.Tensor{out}, nil); err != nil {
		return nil, err
	}
	return out, nil
}
