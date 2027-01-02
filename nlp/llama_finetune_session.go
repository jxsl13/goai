package nlp

import (
	"fmt"
	"slices"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type llamaStepWorkspace interface {
	tensor.Allocator
	reset()
}

// LlamaFineTuneSession shares AdamW state across prepared sequences from
// one model with the same frozen blocks. FP32 uses [nn.AdamF32] and
// requires contiguous weights. Other dtypes use [nn.Adam] with FP64
// moments. Updates are synchronous. Do not copy the session or mutate
// the model concurrently.
type LlamaFineTuneSession struct {
	mu        sync.Mutex
	model     *Llama
	frozen    int
	params    []*tensor.Tensor
	index     map[*tensor.Tensor]int
	optimizer interface{ Step(nn.GradFn) error }
	workspace llamaStepWorkspace
	ctx       *backend.Context
}

// NewAdamWSession binds the trainable parameters of b to a fresh AdamW
// optimizer. Use [DefaultGPTAdamWConfig] for the usual hyperparameters.
// Compatible CPU backends can reuse up to 256 MiB of temporary storage.
// The session does not retain the batch's token activations.
func (b *LlamaFineTuneBatch) NewAdamWSession(config GPTAdamWConfig) (*LlamaFineTuneSession, error) {
	if b == nil || b.model == nil {
		return nil, fmt.Errorf("nlp: need a prepared Llama batch")
	}
	if err := validateGPTAdamWConfig(config); err != nil {
		return nil, err
	}
	ps := b.Params()
	dt := ps[0].Dtype()
	s := &LlamaFineTuneSession{model: b.model, frozen: b.frozen, params: ps, index: make(map[*tensor.Tensor]int, len(ps))}
	for i, p := range ps {
		if p.Dtype() != dt || dt == tensor.F32 && !p.IsContiguous() {
			return nil, fmt.Errorf("nlp: incompatible Llama AdamW parameter %d", i)
		}
		s.index[p] = i
	}
	if dt == tensor.F32 {
		// Reject values that become invalid when the FP32 update
		// coefficients are narrowed (for example a beta rounded to one).
		narrowed := GPTAdamWConfig{
			LR: float64(float32(config.LR)), WeightDecay: float64(float32(config.WeightDecay)),
			Beta1: float64(float32(config.Beta1)), Beta2: float64(float32(config.Beta2)),
			Eps: float64(float32(config.Eps)),
		}
		if err := validateGPTAdamWConfig(narrowed); err != nil {
			return nil, fmt.Errorf("nlp: invalid FP32 coefficients: %w", err)
		}
		opt := nn.NewAdamWF32(ps, config.LR, config.WeightDecay)
		opt.Beta1, opt.Beta2, opt.Eps = config.Beta1, config.Beta2, config.Eps
		s.optimizer = opt
	} else {
		opt := nn.NewAdamW(ps, config.LR, config.WeightDecay)
		opt.Beta1, opt.Beta2, opt.Eps = config.Beta1, config.Beta2, config.Eps
		s.optimizer = opt
	}
	cpu, _ := backend.Get(backend.CPU)
	if provider, ok := cpu.(gptAdamWWorkspaceProvider); ok && b.ctx.Backend == cpu && len(b.routing) == 0 && !b.ctx.HasOpBackendOverrides() {
		const block = 1 << 18
		// Bound view metadata even when the batch shape changes.
		views := make([]any, min(4096, 32+4*len(ps)))
		var w llamaStepWorkspace
		switch dt {
		case tensor.F32:
			w = &f32Workspace{blockSize: block, views: views}
		case tensor.F64:
			w = &trainingWorkspace[float64]{blockSize: block, views: views}
		default:
			w = &trainingWorkspace[uint16]{blockSize: block, views: views}
		}
		if be := provider.GPTAdamWWorkspaceBackend(w); be != nil {
			s.workspace = w
			s.ctx = b.ctx.WithBackend(be)
		}
	}
	return s, nil
}

// Step computes [LlamaFineTuneBatch.LossAndGrad] and applies one AdamW
// update. The returned loss is independent of subsequent steps. Supply
// a prepared batch from the same model and freeze depth on each call.
func (s *LlamaFineTuneSession) Step(b *LlamaFineTuneBatch, targets *tensor.Tensor, opts ...nn.CEOption) (*tensor.Tensor, error) {
	if s == nil || b == nil || s.model == nil || b.model != s.model || b.frozen != s.frozen || !slices.Equal(b.params[b.start:], s.params) {
		return nil, fmt.Errorf("nlp: incompatible Llama fine-tuning batch")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	batch := *b
	if s.workspace != nil && !b.ctx.HasOpBackendOverrides() && len(b.routing) == 0 {
		if cpu, _ := backend.Get(backend.CPU); b.ctx.Backend == cpu {
			batch.ctx = s.ctx
			defer s.workspace.reset()
		}
	}
	loss, grads, err := batch.LossAndGrad(targets, opts...)
	if err != nil {
		return nil, err
	}
	if err = s.optimizer.Step(func(p *tensor.Tensor) *tensor.Tensor { return grads[s.index[p]] }); err != nil {
		return nil, err
	}
	if batch.ctx == s.ctx {
		// Tensor.Cast preserves the source allocator. Copy the scalar or
		// per-token loss to ordinary host memory before recycling the step.
		owned := tensor.New(loss.Dtype(), loss.Shape())
		switch loss.Dtype() {
		case tensor.F32:
			copy(owned.Storage().F32(), loss.Storage().F32()[loss.Offset():][:loss.Numel()])
		case tensor.F64:
			copy(owned.Storage().F64(), loss.Storage().F64()[loss.Offset():][:loss.Numel()])
		default:
			copy(owned.Storage().U16(), loss.Storage().U16()[loss.Offset():][:loss.Numel()])
		}
		return owned, nil
	}
	return loss, nil
}
