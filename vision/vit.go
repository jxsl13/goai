package vision

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// ViT is the Vision Transformer (Dosovitskiy et al. 2021, "An Image is Worth
// 16x16 Words: Transformers for Image Recognition at Scale", §T590/§R236): an
// image is cut into fixed-size square patches, each patch is flattened and
// linearly embedded, a learnable [class] token is prepended and learned 1D
// position embeddings are added; the token sequence then runs through a stack
// of pre-LayerNorm transformer encoder blocks (non-causal multi-head attention
// + GELU MLP, residual around each), and the classification head reads the
// final [class] token.
//
// In plain terms: instead of sliding small filters over the image the way a
// CNN does, the image is treated like a sentence whose "words" are little
// square tiles — and the same transformer machinery that reads text reads the
// tiles. This is the standard vision architecture behind modern image
// classifiers and the vision encoders of every vision-language model
// (SigLIP-class encoders in LLaVA-style systems, §R236).
//
// Further reading: Dosovitskiy et al. 2021 (the paper); Zhai et al. 2023,
// "Sigmoid Loss for Language Image Pre-Training", for the VLM-encoder lineage;
// Steiner et al. 2021, "How to train your ViT", for the training-recipe
// landscape.
type ViT struct {
	Patch  int            // square patch edge length
	Embed  *nn.Linear     // patch embedding [C·p·p → D]
	Class  *tensor.Tensor // learnable [class] token [1, D]
	Pos    *tensor.Tensor // learned position embeddings [N+1, D]
	Blocks []*vitBlock    // pre-LN encoder stack
	Norm   *nn.LayerNorm  // final LayerNorm before the head
	Head   *nn.Linear     // classification head [D → classes]

	channels, size int // expected input geometry (C, H=W=size)
}

// ViTAdamWConfig configures a stateful ViT training session whose parameters,
// gradients, and AdamW moments all use F32 precision.
type ViTAdamWConfig struct {
	LR          float64 // learning rate applied to the adaptive update and decay
	Beta1       float64 // first-moment exponential decay in [0,1)
	Beta2       float64 // second-moment exponential decay in [0,1)
	Eps         float64 // positive denominator floor outside the square root
	WeightDecay float64 // non-negative decoupled AdamW decay coefficient
}

// DefaultViTAdamWConfig returns the canonical AdamW beta and epsilon values.
func DefaultViTAdamWConfig(lr, weightDecay float64) ViTAdamWConfig {
	return ViTAdamWConfig{
		LR: lr, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8, WeightDecay: weightDecay,
	}
}

// ViTAdamWSession owns optimizer state across fixed-batch ViT training steps.
// Accelerator implementations may keep parameters and moments resident; call
// Sync before reading model parameters and Close when the session is done.
type ViTAdamWSession struct {
	mu         sync.Mutex
	model      *ViT
	ctx        *backend.Context
	batch      int
	patches    *tensor.Tensor
	resident   backend.ViTAdamWSession
	portable   *nn.AdamF32
	paramIndex map[*tensor.Tensor]int
	grads      []*tensor.Tensor
	closed     bool
}

// vitBlock is one pre-LN encoder block: x += MHA(LN1(x)); x += MLP(LN2(x)).
type vitBlock struct {
	ln1, ln2 *nn.LayerNorm
	attn     *nlp.MHA
	fc1, fc2 *nn.Linear
}

// ViTOption configures NewViT (functional options, §C12).
type ViTOption func(*vitCfg)

type vitCfg struct {
	patch, dim, depth, heads, mlp int
	dtype                         tensor.Dtype
}

// NOTE on defaults: the ViT option defaults below are DELIBERATELY TINY — sized so the tests
// and runnable examples train in milliseconds, NOT the research configurations. For reference,
// ViT-Base (Dosovitskiy et al. 2021, §R236) uses patch 16, dim 768, depth 12, heads 12, MLP
// 4·dim. Scale these up toward those values for real workloads; the shapes must stay
// consistent (dim divisible by heads, patch dividing the image size).

// WithViTPatch sets the square patch edge length — the size of the image tiles that become the
// transformer's "words".
//
// In plain terms: how finely the image is chopped up. Smaller patches = more tiles = more
// detail but quadratically more attention compute (the sequence length is (size/patch)²);
// larger patches are cheaper but coarser. Boundary behavior — patch must DIVIDE the image size
// (else NewViT errors); patch = size gives a single token (no spatial structure).
//
// Default 4 (a tiny-image demo value; ViT-Base uses 16, §R236).
func WithViTPatch(p int) ViTOption { return func(c *vitCfg) { c.patch = p } }

// WithViTDim sets the embedding dimension D — the width of each token's vector through the
// encoder.
//
// In plain terms: how much "room" each tile's representation has; wider = more capacity and
// more compute/parameters. Boundary behavior — must be divisible by the head count (each head
// gets D/heads channels); too small underfits, too large is wasteful for the task.
//
// Default 32 (a tiny demo value; ViT-Base uses 768, §R236).
func WithViTDim(d int) ViTOption { return func(c *vitCfg) { c.dim = d } }

// WithViTDepth sets the number of transformer encoder blocks stacked in the model.
//
// In plain terms: how many layers of processing — deeper models capture more abstract features
// but cost proportionally more compute and are harder to train. Boundary behavior — depth 1 is
// a single block (shallow); very deep needs residuals + normalization (both present) to train.
//
// Default 2 (a tiny demo value; ViT-Base uses 12, §R236).
func WithViTDepth(n int) ViTOption { return func(c *vitCfg) { c.depth = n } }

// WithViTHeads sets the number of attention heads per block.
//
// In plain terms: attention is split into this many parallel "views", each attending to a
// different subspace of the D channels. Boundary behavior — heads must DIVIDE dim; 1 head is
// ordinary single attention; more heads give finer specialization but each gets fewer channels
// (D/heads).
//
// Default 4 (a tiny demo value; ViT-Base uses 12, §R236).
func WithViTHeads(h int) ViTOption { return func(c *vitCfg) { c.heads = h } }

// WithViTMLP sets the hidden width of the per-block feed-forward MLP.
//
// In plain terms: the size of the little two-layer network applied to each token after
// attention; wider = more per-token capacity. Boundary behavior — narrower than dim bottlenecks
// the block; the standard is a multiple of dim.
//
// Default 4·dim (research-grounded: the paper's 4× expansion ratio, Dosovitskiy et al. 2021,
// §R236 — the near-universal transformer MLP ratio).
func WithViTMLP(m int) ViTOption { return func(c *vitCfg) { c.mlp = m } }

// WithViTDtype sets the parameter dtype.
//
// In plain terms: the numeric precision of the weights — F32 (default) is the safe, accurate
// choice; F64 doubles memory for extra precision (mainly useful for gradient checks). Boundary
// behavior: a dtype enum, no numeric extremes. Default F32 (the standard training precision).
func WithViTDtype(d tensor.Dtype) ViTOption { return func(c *vitCfg) { c.dtype = d } }

// NewViT builds a ViT classifier for [channels, size, size] images and the given
// number of classes. Deterministic via seed. The image size must be a multiple of
// the patch size; the class-token and position parameters are initialized at
// 0.02·N(0,1) (the paper's truncated-normal scale).
func NewViT(channels, size, classes int, seed uint64, opts ...ViTOption) (*ViT, error) {
	if channels <= 0 || size <= 0 || classes <= 0 {
		return nil, fmt.Errorf("vision: NewViT needs channels, size, classes > 0")
	}
	cfg := vitCfg{patch: 4, dim: 32, depth: 2, heads: 4, dtype: tensor.F32}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.mlp == 0 {
		cfg.mlp = 4 * cfg.dim
	}
	if cfg.patch <= 0 || size%cfg.patch != 0 {
		return nil, fmt.Errorf("vision: patch %d must divide image size %d", cfg.patch, size)
	}
	if cfg.dim%cfg.heads != 0 {
		return nil, fmt.Errorf("vision: dim %d must be divisible by heads %d", cfg.dim, cfg.heads)
	}
	n := (size / cfg.patch) * (size / cfg.patch)
	m := &ViT{Patch: cfg.patch, channels: channels, size: size}
	patchDim := channels * cfg.patch * cfg.patch
	m.Embed = nn.NewLinear(cfg.dtype, patchDim, cfg.dim, seed)
	m.Class = scaleInPlace(tensor.Randn(cfg.dtype, seed+1, tensor.Shape{1, cfg.dim}), 0.02)
	m.Pos = scaleInPlace(tensor.Randn(cfg.dtype, seed+2, tensor.Shape{n + 1, cfg.dim}), 0.02)
	for i := range cfg.depth {
		s := seed + 10 + uint64(i)*8
		//perfscan:ignore PS6016 Shape literal in constructor depth loop; one-time init
		wq := scaleInPlace(tensor.Randn(cfg.dtype, s, tensor.Shape{cfg.dim, cfg.dim}), 0.02)
		//perfscan:ignore PS6016 Shape literal in constructor; one-time init
		wk := scaleInPlace(tensor.Randn(cfg.dtype, s+1, tensor.Shape{cfg.dim, cfg.dim}), 0.02)
		//perfscan:ignore PS6016 Shape literal in constructor; one-time init
		wv := scaleInPlace(tensor.Randn(cfg.dtype, s+2, tensor.Shape{cfg.dim, cfg.dim}), 0.02)
		//perfscan:ignore PS6016 Shape literal in constructor; one-time init
		wo := scaleInPlace(tensor.Randn(cfg.dtype, s+3, tensor.Shape{cfg.dim, cfg.dim}), 0.02)
		attn, err := nlp.NewMHA(cfg.heads, wq, wk, wv, wo)
		if err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, &vitBlock{
			ln1:  nn.NewLayerNorm(cfg.dtype, cfg.dim),
			ln2:  nn.NewLayerNorm(cfg.dtype, cfg.dim),
			attn: attn,
			fc1:  nn.NewLinear(cfg.dtype, cfg.dim, cfg.mlp, s+4),
			fc2:  nn.NewLinear(cfg.dtype, cfg.mlp, cfg.dim, s+5),
		})
	}
	m.Norm = nn.NewLayerNorm(cfg.dtype, cfg.dim)
	m.Head = nn.NewLinear(cfg.dtype, cfg.dim, classes, seed+3)
	return m, nil
}

// scaleInPlace multiplies every element of a freshly created parameter tensor.
func scaleInPlace(t *tensor.Tensor, f float64) *tensor.Tensor {
	switch t.Dtype() {
	case tensor.F64:
		for i, v := range t.Storage().F64() {
			t.Storage().F64()[i] = v * f
		}
	case tensor.F32:
		for i, v := range t.Storage().F32() {
			t.Storage().F32()[i] = v * float32(f)
		}
	}
	return t
}

// Params returns every trainable tensor (for the optimizers).
func (m *ViT) Params() []*tensor.Tensor {
	out := []*tensor.Tensor{m.Class, m.Pos}
	out = append(out, m.Embed.Params()...)
	for _, b := range m.Blocks {
		out = append(out, b.ln1.Params()...)
		out = append(out, b.attn.Wq, b.attn.Wk, b.attn.Wv, b.attn.Wo)
		out = append(out, b.ln2.Params()...)
		out = append(out, b.fc1.Params()...)
		out = append(out, b.fc2.Params()...)
	}
	out = append(out, m.Norm.Params()...)
	out = append(out, m.Head.Params()...)
	return out
}

// vitLossAndGradBackend is an optional whole-objective capability. Returning
// supported=false asks LossAndGrad to execute its portable tape fallback;
// supported=true with an error reports an attempted accelerator failure.
type vitLossAndGradBackend interface {
	ViTLossAndGradF32(inputs []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) (
		loss *tensor.Tensor, grads []*tensor.Tensor, supported bool, err error)
}

type vitAdamWSessionBackend interface {
	NewViTAdamWSessionF32(params []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs, optim backend.ViTAdamWAttrs) (
		session backend.ViTAdamWSession, supported bool, err error)
}

// NewAdamWSession creates a fixed-batch F32 AdamW training session. The
// portable implementation evaluates LossAndGrad then updates F32 moment state;
// capable backends may retain every large tensor across calls. A session owns
// exclusive mutation of model parameters until Close returns.
func (m *ViT) NewAdamWSession(ctx *backend.Context, batch int, config ViTAdamWConfig) (*ViTAdamWSession, error) {
	if m == nil {
		return nil, errors.New("vision: ViT.NewAdamWSession called on nil model")
	}
	if batch <= 0 {
		return nil, fmt.Errorf("vision: ViT AdamW batch must be positive, got %d", batch)
	}
	if err := validateViTAdamWConfig(config); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, errors.New("vision: ViT AdamW session needs a context backend")
	}
	params := m.Params()
	for i, parameter := range params {
		if parameter == nil || parameter.Dtype() != tensor.F32 || !parameter.IsContiguous() || parameter.Offset() != 0 {
			return nil, fmt.Errorf("vision: ViT AdamW parameter %d requires contiguous offset-zero F32 storage", i)
		}
	}
	s := &ViTAdamWSession{
		model: m, ctx: ctx, batch: batch,
		paramIndex: make(map[*tensor.Tensor]int, len(params)),
		grads:      make([]*tensor.Tensor, len(params)),
	}
	for i, parameter := range params {
		s.paramIndex[parameter] = i
	}
	optim := backend.ViTAdamWAttrs{
		LR: config.LR, Beta1: config.Beta1, Beta2: config.Beta2,
		Eps: config.Eps, WeightDecay: config.WeightDecay,
	}
	if accelerated, ok := ctx.Backend.(vitAdamWSessionBackend); ok && ctx.Recorder == nil {
		images := tensor.New(tensor.F32, tensor.Shape{batch, m.channels, m.size, m.size})
		targets := tensor.New(tensor.F32, tensor.Shape{batch})
		if attrs, eligible := m.lossAndGradAttrs(images, targets); eligible {
			resident, supported, err := accelerated.NewViTAdamWSessionF32(params, attrs, optim)
			if supported {
				if err != nil {
					return nil, err
				}
				if resident == nil {
					return nil, errors.New("vision: ViT AdamW backend returned a nil resident session")
				}
				s.resident = resident
				s.patches = tensor.New(tensor.F32, tensor.Shape{batch * attrs.Patches, attrs.PatchDim})
				return s, nil
			}
		}
	}
	s.portable = nn.NewAdamWF32(params, config.LR, config.WeightDecay)
	s.portable.Beta1, s.portable.Beta2, s.portable.Eps = config.Beta1, config.Beta2, config.Eps
	return s, nil
}

func validateViTAdamWConfig(config ViTAdamWConfig) error {
	finite := func(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }
	if !finite(config.LR) || config.LR <= 0 {
		return errors.New("vision: ViT AdamW learning rate must be finite and positive")
	}
	if !finite(config.Beta1) || config.Beta1 < 0 || config.Beta1 >= 1 ||
		!finite(config.Beta2) || config.Beta2 < 0 || config.Beta2 >= 1 {
		return errors.New("vision: ViT AdamW betas must be finite and in [0,1)")
	}
	if !finite(config.Eps) || config.Eps <= 0 {
		return errors.New("vision: ViT AdamW epsilon must be finite and positive")
	}
	if !finite(config.WeightDecay) || config.WeightDecay < 0 {
		return errors.New("vision: ViT AdamW weight decay must be finite and non-negative")
	}
	return nil
}

// Step evaluates one mean-cross-entropy objective and applies one AdamW update.
// Its returned scalar loss is materialized on the host; resident parameters are
// not copied back until Sync or Close.
func (s *ViTAdamWSession) Step(images, targets *tensor.Tensor) (*tensor.Tensor, error) {
	if s == nil {
		return nil, errors.New("vision: nil ViT AdamW session")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, errors.New("vision: ViT AdamW session is closed")
	}
	if err := s.validateInputs(images, targets); err != nil {
		return nil, err
	}
	if s.resident != nil {
		if err := s.model.patchifyBatchInto(s.patches, images); err != nil {
			return nil, err
		}
		return s.resident.Step(s.patches, targets)
	}
	loss, grads, err := s.model.LossAndGrad(s.ctx, images, targets)
	if err != nil {
		return nil, err
	}
	copy(s.grads, grads)
	if err := s.portable.Step(func(parameter *tensor.Tensor) *tensor.Tensor {
		return s.grads[s.paramIndex[parameter]]
	}); err != nil {
		return nil, err
	}
	return loss, nil
}

func (s *ViTAdamWSession) validateInputs(images, targets *tensor.Tensor) error {
	if images == nil || images.Dtype() != tensor.F32 || images.Ndim() != 4 ||
		!images.IsContiguous() || images.Offset() != 0 || images.Shape()[0] != s.batch ||
		images.Shape()[1] != s.model.channels || images.Shape()[2] != s.model.size || images.Shape()[3] != s.model.size {
		return fmt.Errorf("vision: ViT AdamW images must be contiguous offset-zero F32 [%d,%d,%d,%d]", s.batch, s.model.channels, s.model.size, s.model.size)
	}
	if targets == nil || targets.Dtype() != tensor.F32 || targets.Ndim() != 1 ||
		!targets.IsContiguous() || targets.Offset() != 0 || targets.Shape()[0] != s.batch {
		return fmt.Errorf("vision: ViT AdamW targets must be contiguous offset-zero F32 [%d]", s.batch)
	}
	classes := s.model.Head.W.Shape()[1]
	for _, value := range targets.Storage().F32() {
		target := int(value)
		if value != float32(target) || target < 0 || target >= classes {
			return fmt.Errorf("vision: ViT AdamW target %v outside classes %d", value, classes)
		}
	}
	return nil
}

// Sync copies resident parameters into the model. It is a no-op for the
// portable session, whose parameters are already host-visible and current.
func (s *ViTAdamWSession) Sync() error {
	if s == nil {
		return errors.New("vision: nil ViT AdamW session")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errors.New("vision: ViT AdamW session is closed")
	}
	if s.resident == nil {
		return nil
	}
	return s.resident.Sync(s.model.Params())
}

// Close synchronizes the final parameter state and releases backend resources.
// It is safe to call more than once.
func (s *ViTAdamWSession) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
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
func (m *ViT) LossAndGrad(ctx *backend.Context, images, targets *tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, error) {
	if m == nil {
		return nil, nil, errors.New("vision: ViT.LossAndGrad called on nil model")
	}
	if images == nil || targets == nil {
		return nil, nil, errors.New("vision: ViT.LossAndGrad needs non-nil images and targets")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, nil, errors.New("vision: ViT.LossAndGrad needs a context backend")
	}

	if ctx.Recorder == nil {
		if accelerated, ok := ctx.Backend.(vitLossAndGradBackend); ok {
			if attrs, eligible := m.lossAndGradAttrs(images, targets); eligible {
				params := m.Params()
				if host := vitGraphHostContext(ctx, images, targets, params, attrs); host != nil {
					ctx = host
				} else {
					patches, err := m.patchifyBatch(images)
					if err != nil {
						return nil, nil, err
					}
					inputs := make([]*tensor.Tensor, 0, 2+len(params))
					inputs = append(inputs, patches, targets)
					inputs = append(inputs, params...)
					loss, grads, supported, err := accelerated.ViTLossAndGradF32(inputs, attrs)
					if supported {
						if err != nil {
							return nil, nil, err
						}
						if loss == nil || len(grads) != len(params) {
							return nil, nil, fmt.Errorf("vision: ViT loss-and-gradient backend returned %d gradients for %d parameters", len(grads), len(params))
						}
						return loss, grads, nil
					}
				}
			}
		}
	}

	tape := autograd.NewTapeOn(ctx.Backend)
	recording := ctx.WithRecorder(tape)
	logits, err := m.Forward(recording, images)
	if err != nil {
		return nil, nil, err
	}
	loss, err := nn.CrossEntropy(recording, logits, targets)
	if err != nil {
		return nil, nil, err
	}
	if err := tape.Backward(loss); err != nil {
		return nil, nil, err
	}
	params := m.Params()
	grads := make([]*tensor.Tensor, len(params))
	for i, parameter := range params {
		grads[i] = tape.Grad(parameter)
		if grads[i] == nil {
			return nil, nil, fmt.Errorf("vision: ViT parameter %d has no gradient", i)
		}
	}
	return loss, grads, nil
}

func (m *ViT) lossAndGradAttrs(images, targets *tensor.Tensor) (backend.ViTLossAndGradAttrs, bool) {
	if targets.Dtype() != tensor.F32 || targets.Ndim() != 1 ||
		images.Ndim() != 4 || targets.Shape()[0] != images.Shape()[0] || len(m.Blocks) > 8 {
		return backend.ViTLossAndGradAttrs{}, false
	}
	return m.graphAttrs(images.Shape()[0])
}

func (m *ViT) graphAttrs(batch int) (backend.ViTLossAndGradAttrs, bool) {
	if m.Patch <= 0 || m.Embed == nil || m.Embed.W == nil || m.Embed.B == nil ||
		m.Class == nil || m.Class.Dtype() != tensor.F32 || m.Pos == nil || m.Pos.Ndim() != 2 ||
		m.Norm == nil || m.Norm.Gamma == nil ||
		m.Norm.Beta == nil || m.Head == nil || m.Head.W == nil || m.Head.B == nil ||
		len(m.Blocks) == 0 || len(m.Blocks) > 12 || m.Embed.W.Ndim() != 2 || m.Head.W.Ndim() != 2 {
		return backend.ViTLossAndGradAttrs{}, false
	}
	dim := m.Embed.W.Shape()[1]
	classes := m.Head.W.Shape()[1]
	patches := m.Pos.Shape()[0] - 1
	patchDim := m.Embed.W.Shape()[0]
	if batch <= 0 || dim <= 0 || classes <= 0 || patches <= 0 {
		return backend.ViTLossAndGradAttrs{}, false
	}
	first := m.Blocks[0]
	if first == nil || first.ln1 == nil || first.ln2 == nil || first.attn == nil ||
		first.fc1 == nil || first.fc1.W == nil || first.fc1.W.Ndim() != 2 {
		return backend.ViTLossAndGradAttrs{}, false
	}
	hidden := first.fc1.W.Shape()[1]
	heads, eps1, eps2 := first.attn.Heads, first.ln1.Eps, first.ln2.Eps
	for _, block := range m.Blocks {
		if !eligibleViTLossAndGradBlock(block, dim, hidden, heads, eps1, eps2) {
			return backend.ViTLossAndGradAttrs{}, false
		}
	}
	return backend.ViTLossAndGradAttrs{
		Depth: len(m.Blocks), Batch: batch, Patches: patches, PatchDim: patchDim,
		Dim: dim, Hidden: hidden, Heads: heads, Classes: classes,
		Eps1: eps1, Eps2: eps2, FinalEps: m.Norm.Eps,
	}, true
}

func eligibleViTLossAndGradBlock(block *vitBlock, dim, hidden, heads int, eps1, eps2 float64) bool {
	if block == nil || block.ln1 == nil || block.ln2 == nil || block.attn == nil ||
		block.fc1 == nil || block.fc2 == nil || block.fc1.B == nil || block.fc2.B == nil ||
		block.ln1.Eps != eps1 || block.ln2.Eps != eps2 || block.attn.Heads != heads ||
		block.attn.Causal || block.attn.Mask != nil {
		return false
	}
	for _, name := range []string{"q", "k", "v", "o"} {
		if block.attn.LoRA[name] != nil || block.attn.Bias[name] != nil {
			return false
		}
	}
	for _, value := range []*tensor.Tensor{
		block.ln1.Gamma, block.ln1.Beta, block.attn.Wq, block.attn.Wk,
		block.attn.Wv, block.attn.Wo, block.ln2.Gamma, block.ln2.Beta,
		block.fc1.W, block.fc1.B, block.fc2.W, block.fc2.B,
	} {
		if value == nil {
			return false
		}
	}
	return block.fc1.W.Ndim() == 2 && block.fc1.W.Shape()[0] == dim && block.fc1.W.Shape()[1] == hidden &&
		block.fc2.W.Ndim() == 2 && block.fc2.W.Shape()[0] == hidden && block.fc2.W.Shape()[1] == dim
}

// patchify flattens one [C,H,W] image into [N, C·p·p] patch rows (row-major over
// the patch grid, channel-major within a patch — the paper's flattening). The
// image carries no gradient, so this runs outside the tape.
func (m *ViT) patchify(img *tensor.Tensor) (*tensor.Tensor, error) {
	sh := img.Shape()
	if img.Ndim() != 3 || sh[0] != m.channels || sh[1] != m.size || sh[2] != m.size {
		return nil, fmt.Errorf("vision: ViT expects [%d,%d,%d] images, got %v", m.channels, m.size, m.size, sh)
	}
	p := m.Patch
	grid := m.size / p
	n := grid * grid
	read := makeReader(img.Contiguous())
	data := make([]float64, 0, n*m.channels*p*p)
	//perfscan:ignore PS3032 patchify preprocessing, movement-bound, small share vs layers
	for py := range grid {
		for px := range grid {
			for c := range m.channels {
				for dy := range p {
					for dx := range p {
						data = append(data, read(((c*m.size)+py*p+dy)*m.size+px*p+dx))
					}
				}
			}
		}
	}
	out := tensor.New(m.Class.Dtype(), tensor.Shape{n, m.channels * p * p})
	switch out.Dtype() {
	case tensor.F64:
		copy(out.Storage().F64(), data)
	case tensor.F32:
		dst := out.Storage().F32()
		for i, v := range data {
			dst[i] = float32(v)
		}
	default:
		return nil, fmt.Errorf("vision: ViT supports F32/F64, got %v", out.Dtype())
	}
	return out, nil
}

// patchifyBatch packs [B,C,H,W] directly into [B*N,C*p*p]. Unlike repeated
// patchify calls followed by Concat, it allocates only the final detached host
// tensor and preserves the batch-major patch order consumed by the fused patch
// sequence boundary.
func (m *ViT) patchifyBatch(images *tensor.Tensor) (*tensor.Tensor, error) {
	sh := images.Shape()
	if images.Ndim() != 4 || sh[1] != m.channels || sh[2] != m.size || sh[3] != m.size {
		return nil, fmt.Errorf("vision: ViT expects [batch,%d,%d,%d] images, got %v", m.channels, m.size, m.size, sh)
	}
	grid := m.size / m.Patch
	out := tensor.New(m.Class.Dtype(), tensor.Shape{sh[0] * grid * grid, m.channels * m.Patch * m.Patch})
	if err := m.patchifyBatchInto(out, images); err != nil {
		return nil, err
	}
	return out, nil
}

// patchifyBatchInto reuses the caller-owned packed tensor. Resident training
// sessions use it to keep Go allocation out of the per-step input boundary.
func (m *ViT) patchifyBatchInto(out, images *tensor.Tensor) error {
	sh := images.Shape()
	if images.Ndim() != 4 || sh[1] != m.channels || sh[2] != m.size || sh[3] != m.size {
		return fmt.Errorf("vision: ViT expects [batch,%d,%d,%d] images, got %v", m.channels, m.size, m.size, sh)
	}
	batch := sh[0]
	p := m.Patch
	grid := m.size / p
	n := grid * grid
	patchDim := m.channels * p * p
	if out == nil || out.Ndim() != 2 || out.Shape()[0] != batch*n || out.Shape()[1] != patchDim ||
		!out.IsContiguous() || out.Offset() != 0 {
		return fmt.Errorf("vision: ViT packed patch destination must be contiguous offset-zero [%d,%d]", batch*n, patchDim)
	}
	in := images.Contiguous()

	// The model hot path keeps image and parameter dtypes equal. Keep those
	// cases typed so F32 packing never detours through a float64 scratch slice.
	switch {
	case in.Dtype() == tensor.F32 && out.Dtype() == tensor.F32:
		src, dst := in.Storage().F32(), out.Storage().F32()
		packViTBatch(dst, src, batch, m.channels, m.size, p, grid, n, patchDim)
	case in.Dtype() == tensor.F64 && out.Dtype() == tensor.F64:
		src, dst := in.Storage().F64(), out.Storage().F64()
		packViTBatch(dst, src, batch, m.channels, m.size, p, grid, n, patchDim)
	case in.Dtype() == tensor.F64 && out.Dtype() == tensor.F32:
		src, dst := in.Storage().F64(), out.Storage().F32()
		packViTBatchConvert(dst, src, batch, m.channels, m.size, p, grid, n, patchDim)
	case in.Dtype() == tensor.F32 && out.Dtype() == tensor.F64:
		src, dst := in.Storage().F32(), out.Storage().F64()
		packViTBatchConvert(dst, src, batch, m.channels, m.size, p, grid, n, patchDim)
	default:
		return fmt.Errorf("vision: ViT patchify supports F32/F64, got input %v and output %v", in.Dtype(), out.Dtype())
	}
	return nil
}

type vitFloat interface {
	~float32 | ~float64
}

func packViTBatch[T vitFloat](dst, src []T, batch, channels, size, patch, grid, patches, patchDim int) {
	for b := range batch {
		for py := range grid {
			for px := range grid {
				row := (b*patches + py*grid + px) * patchDim
				for c := range channels {
					for dy := range patch {
						srcStart := ((b*channels+c)*size+py*patch+dy)*size + px*patch
						dstStart := row + (c*patch+dy)*patch
						copy(dst[dstStart:dstStart+patch], src[srcStart:srcStart+patch])
					}
				}
			}
		}
	}
}

func packViTBatchConvert[D, S vitFloat](dst []D, src []S, batch, channels, size, patch, grid, patches, patchDim int) {
	for b := range batch {
		for py := range grid {
			for px := range grid {
				row := (b*patches + py*grid + px) * patchDim
				for c := range channels {
					for dy := range patch {
						srcStart := ((b*channels+c)*size+py*patch+dy)*size + px*patch
						dstStart := row + (c*patch+dy)*patch
						for dx := range patch {
							dst[dstStart+dx] = D(src[srcStart+dx])
						}
					}
				}
			}
		}
	}
}

// makeReader returns a flat-index reader over a contiguous F32/F64 tensor.
func makeReader(t *tensor.Tensor) func(int) float64 {
	if t.Dtype() == tensor.F64 {
		s := t.Storage().F64()
		return func(i int) float64 { return s[i] }
	}
	s := t.Storage().F32()
	return func(i int) float64 { return float64(s[i]) }
}

type vitForwardGraphBackend interface {
	ViTForwardF32([]*tensor.Tensor, backend.ViTLossAndGradAttrs) (*tensor.Tensor, bool, error)
}

type vitGraphHostPlanner interface {
	ViTGraphHostBackend(backend.ViTLossAndGradAttrs, bool) backend.Backend
}

func vitGraphHostContext(ctx *backend.Context, images, targets *tensor.Tensor, params []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) *backend.Context {
	planner, ok := ctx.Backend.(vitGraphHostPlanner)
	if !ok || vitGraphHasOverrides(ctx) {
		return nil
	}
	host := planner.ViTGraphHostBackend(attrs, targets != nil)
	if host == nil || images.Dtype() != tensor.F32 || images.Device().Kind() != tensor.KindCPU {
		return nil
	}
	if targets != nil {
		if targets.Device().Kind() != tensor.KindCPU {
			return nil
		}
		for row := range attrs.Batch {
			label := targets.AtF64(row)
			if !(label >= 0 && label < float64(attrs.Classes) && label == float64(int(label))) {
				return nil
			}
		}
	}
	for _, param := range params {
		if param == nil || param.Dtype() != tensor.F32 || param.Device().Kind() != tensor.KindCPU {
			return nil
		}
	}
	return ctx.WithBackend(host)
}

func (m *ViT) executeForwardGraph(ctx *backend.Context, images *tensor.Tensor) (*backend.Context, *tensor.Tensor, error) {
	if ctx == nil || ctx.Recorder != nil {
		return ctx, nil, nil
	}
	graph, ok := ctx.Backend.(vitForwardGraphBackend)
	if !ok || vitGraphHasOverrides(ctx) {
		return ctx, nil, nil
	}
	attrs, eligible := m.graphAttrs(images.Shape()[0])
	if !eligible {
		return ctx, nil, nil
	}
	params := m.Params()
	if host := vitGraphHostContext(ctx, images, nil, params, attrs); host != nil {
		return host, nil, nil
	}
	patches, err := m.patchifyBatch(images)
	if err != nil {
		return ctx, nil, err
	}
	inputs := append([]*tensor.Tensor{patches, nil}, params...)
	logits, supported, err := graph.ViTForwardF32(inputs, attrs)
	if !supported {
		return ctx, nil, nil
	}
	if err != nil {
		return ctx, nil, err
	}
	if logits == nil {
		return ctx, nil, errors.New("vision: ViT forward graph returned nil logits")
	}
	return ctx, logits, nil
}

func vitGraphHasOverrides(ctx *backend.Context) bool {
	for _, op := range []backend.Op{
		backend.OpPatchEmbedSequence, backend.OpMatMul, backend.OpAddBias, backend.OpLayerNorm,
		backend.OpMHA, backend.OpGELU, backend.OpAdd, backend.OpConcat, backend.OpSlice, backend.OpReshape,
		backend.OpPreNormTransformerStack, backend.OpPreNormTransformerBlock, backend.OpPreNormAttention,
		backend.OpPreNormFFN, backend.OpLayerNormSequenceClassifier,
	} {
		if _, overridden := ctx.OpBackendOverride(op); overridden {
			return true
		}
	}
	return false
}

// Forward computes class logits [batch, classes] for images x [batch, C, H, W]
// (a single [C,H,W] image is also accepted and treated as batch 1).
func (m *ViT) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Ndim() == 3 {
		return m.forwardOne(ctx, x)
	}
	if x.Ndim() != 4 {
		return nil, fmt.Errorf("vision: ViT expects [batch,C,H,W] or [C,H,W], got %v", x.Shape())
	}
	ctx, logits, err := m.executeForwardGraph(ctx, x)
	if err != nil || logits != nil {
		return logits, err
	}
	// Batched path: run the whole batch through the encoder as ONE packed [B·(N+1), D] sequence set,
	// so every projection/embed/MLP/head is a single large GEMM instead of B tiny per-image ones (the
	// per-image loop's cost, BENCHMARKS.md §7 / T908). Only the core softmax(QKᵀ)V stays per-sequence
	// (MHA.ForwardBatched). Numerically identical to looping forwardOne — every op here is row-wise.
	B := x.Shape()[0]
	S := m.Pos.Shape()[0] // N+1 tokens (class + patches)
	N := S - 1
	usePatchSequence := false
	if ctx != nil && ctx.Backend != nil && m.Embed != nil && m.Embed.B != nil {
		_, forward := ctx.Backend.Kernel(backend.OpPatchEmbedSequence, m.Class.Dtype())
		_, backward := ctx.Backend.Kernel(backend.OpPatchEmbedSequenceBackward, m.Class.Dtype())
		usePatchSequence = forward && backward
	}
	if usePatchSequence {
		// Image patching is detached preprocessing. Pack the complete batch into
		// its final matrix directly instead of recording B Slice/Reshape calls,
		// B temporary patch tensors, and a final Concat.
		allPatches, err := m.patchifyBatch(x)
		if err != nil {
			return nil, err
		}
		packed, err := backend.Execute(ctx, backend.OpPatchEmbedSequence, []*tensor.Tensor{
			allPatches, m.Class, m.Pos, m.Embed.W, m.Embed.B,
		}, backend.PatchEmbedSequenceAttrs{Batch: B})
		if err != nil {
			return nil, err
		}
		h, err := m.forwardBlocks(ctx, packed[0], B)
		if err != nil {
			return nil, err
		}
		return m.forwardPackedClassifier(ctx, h, B, S)
	}
	// patchify each image (no gradient) and stack into one [B·N, C·p·p] matrix for a single Embed GEMM.
	patchRows := make([]*tensor.Tensor, B)
	//perfscan:ignore PS4011 per-image slice loop bounded by batch; deliberate batching
	for b := range B {
		//perfscan:ignore PS6018 movement-fusion breaks autograd; movement-only
		img, err := visExec1(ctx, backend.OpSlice, backend.SliceAttrs{Axis: 0, Start: b, End: b + 1}, x)
		if err != nil {
			return nil, err
		}
		//perfscan:ignore PS6016 invariant ReshapeAttrs literal; resource-only
		one, err := visExec1(ctx, backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{m.channels, m.size, m.size}}, img)
		if err != nil {
			return nil, err
		}
		if patchRows[b], err = m.patchify(one); err != nil {
			return nil, err
		}
	}
	allPatches, err := backend.Execute(ctx, backend.OpConcat, patchRows, backend.ConcatAttrs{Axis: 0})
	if err != nil {
		return nil, err
	}
	emb, err := m.Embed.Forward(ctx, allPatches[0]) // [B·N, D]
	if err != nil {
		return nil, err
	}
	// Prepend the [class] token and add position embeddings per image → packed [B·(N+1), D].
	seqs := make([]*tensor.Tensor, B)
	//perfscan:ignore PS4011 per-image slice loop bounded by batch
	for b := range B {
		pb, err := visExec1(ctx, backend.OpSlice, backend.SliceAttrs{Axis: 0, Start: b * N, End: (b + 1) * N}, emb)
		if err != nil {
			return nil, err
		}
		cat, err := visExec2(ctx, backend.OpConcat, backend.ConcatAttrs{Axis: 0}, m.Class, pb)
		if err != nil {
			return nil, err
		}
		wp, err := visExec2(ctx, backend.OpAdd, nil, cat, m.Pos)
		if err != nil {
			return nil, err
		}
		seqs[b] = wp
	}
	packed, err := backend.Execute(ctx, backend.OpConcat, seqs, backend.ConcatAttrs{Axis: 0})
	if err != nil {
		return nil, err
	}
	h, err := m.forwardBlocks(ctx, packed[0], B)
	if err != nil {
		return nil, err
	}
	return m.forwardPackedClassifier(ctx, h, B, S)
}

func (m *ViT) forwardPackedClassifier(ctx *backend.Context, h *tensor.Tensor, batch, seq int) (*tensor.Tensor, error) {
	if ctx != nil && ctx.Backend != nil && m.Norm != nil && m.Head != nil && m.Head.B != nil {
		_, forward := ctx.Backend.Kernel(backend.OpLayerNormSequenceClassifier, h.Dtype())
		_, backward := ctx.Backend.Kernel(backend.OpLayerNormSequenceClassifierBackward, h.Dtype())
		if forward && backward {
			// The fused operation may eliminate unobserved patch-row norms; its
			// portable implementation preserves the exact composite semantics.
			logits, err := backend.Execute(ctx, backend.OpLayerNormSequenceClassifier, []*tensor.Tensor{
				h, m.Norm.Gamma, m.Norm.Beta, m.Head.W, m.Head.B,
			}, backend.LayerNormSequenceClassifierAttrs{Batch: batch, Eps: m.Norm.Eps})
			if err != nil {
				return nil, err
			}
			return logits[0], nil
		}
	}
	if h, err := m.Norm.Forward(ctx, h); err != nil {
		return nil, err
	} else {
		// Gather each image's [class] row (row b·S) → [B, D] and run the
		// classification head once.
		clsRows := make([]*tensor.Tensor, batch)
		for b := range batch {
			cr, err := visExec1(ctx, backend.OpSlice, backend.SliceAttrs{Axis: 0, Start: b * seq, End: b*seq + 1}, h)
			if err != nil {
				return nil, err
			}
			clsRows[b] = cr
		}
		cls, err := backend.Execute(ctx, backend.OpConcat, clsRows, backend.ConcatAttrs{Axis: 0})
		if err != nil {
			return nil, err
		}
		return m.Head.Forward(ctx, cls[0])
	}
}

// Features returns the encoder's final token representations [N+1, D] for one
// [C,H,W] image — row 0 is the [class] token, rows 1..N the patch tokens, all
// after the final LayerNorm. This is the vision-encoder output a VLM projector
// consumes (LLaVA-style systems take the patch rows, §T592); Forward is
// Features' class row through the classification head.
func (m *ViT) Features(ctx *backend.Context, img *tensor.Tensor) (*tensor.Tensor, error) {
	patches, err := m.patchify(img)
	if err != nil {
		return nil, err
	}
	x, err := m.Embed.Forward(ctx, patches)
	if err != nil {
		return nil, err
	}
	cat, err := visExec2(ctx, backend.OpConcat, backend.ConcatAttrs{Axis: 0}, m.Class, x)
	if err != nil {
		return nil, err
	}
	seq, err := visExec2(ctx, backend.OpAdd, nil, cat, m.Pos)
	if err != nil {
		return nil, err
	}
	h, err := m.forwardBlocks(ctx, seq, 1)
	if err != nil {
		return nil, err
	}
	return m.Norm.Forward(ctx, h)
}

// forwardOne runs one [C,H,W] image to [1, classes] logits.
func (m *ViT) forwardOne(ctx *backend.Context, img *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.Features(ctx, img)
	if err != nil {
		return nil, err
	}
	cls, err := visExec1(ctx, backend.OpSlice, backend.SliceAttrs{Axis: 0, Start: 0, End: 1}, h) // the [class] row
	if err != nil {
		return nil, err
	}
	return m.Head.Forward(ctx, cls) // [1, classes]
}

// forwardBatched is vitBlock.forward over a packed [batch·seq, D] batch: identical op sequence, but
// the attention runs through MHA.ForwardBatched (batched projections, per-sequence SDPA). LN, the MLP
// GEMMs, GELU and the residual adds are all row-wise, so they operate on the packed matrix unchanged.
func (b *vitBlock) forwardBatched(ctx *backend.Context, x *tensor.Tensor, batch int) (*tensor.Tensor, error) {
	return nlp.ForwardPreNormTransformerBlock(ctx, x, b.attn, b.ln1, b.ln2, b.fc1, b.fc2, batch)
}

func (b *vitBlock) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return nlp.ForwardPreNormTransformerBlock(ctx, x, b.attn, b.ln1, b.ln2, b.fc1, b.fc2, 1)
}

func (m *ViT) forwardBlocks(ctx *backend.Context, x *tensor.Tensor, batch int) (*tensor.Tensor, error) {
	blocks := make([]nlp.PreNormTransformerBlock, len(m.Blocks))
	for i, block := range m.Blocks {
		blocks[i] = nlp.PreNormTransformerBlock{
			Attention: block.attn,
			Norm1:     block.ln1,
			Norm2:     block.ln2,
			Up:        block.fc1,
			Down:      block.fc2,
		}
	}
	return nlp.ForwardPreNormTransformerStack(ctx, x, blocks, batch)
}
