package nlp

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/tensor"
)

// generateQuantSteps advances the model's private state for every prompt
// token. Only a token followed by a sampling decision needs logits. The
// caller caps the budget for models with a fixed context window.
func generateQuantSteps[S any](prompt []int, maxNew, vocab int, s TokenSampler, opts []GenerateOption,
	newState func() *S, step func(ctx *backend.Context, state *S, token, pos int, wantLogits bool) (*tensor.Tensor, error)) ([]int, error) {
	one := func(ctx *backend.Context, state *S, tokens []int, pos int, wantLogits bool) (*tensor.Tensor, error) {
		return step(ctx, state, tokens[0], pos, wantLogits)
	}
	return generateQuantBatches(prompt, maxNew, vocab, s, opts, newState, 1, one)
}

// generateQuantBatches groups prompt rows on the built-in CPU backend.
// Every generated token still advances the state one row at a time.
func generateQuantBatches[S any](prompt []int, maxNew, vocab int, s TokenSampler, opts []GenerateOption, newState func() *S, width int,
	step func(*backend.Context, *S, []int, int, bool) (*tensor.Tensor, error)) ([]int, error) {
	gc := generation.Resolve(opts)
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	ctx := backend.NewContext()
	if width > 1 {
		cpu, ok := backend.Get(backend.CPU)
		if !ok || ctx.Backend != cpu {
			width = 1
		}
	}
	tileCtx := ctx
	if width > 1 && len(prompt) > 1 && maxNew >= 0 && !kvAppendViaConcat {
		// The KV cache outlives the workspace. Reserve the known prefix and
		// at most one tile of continuation, even with an unbounded budget.
		capacity := len(prompt) + min(width, max(1, maxNew)-1)
		tileCtx = newPromptContext(ctx, capacity)
	}
	state := newState()
	out := slices.Clone(prompt)
	var logits *tensor.Tensor
	var err error
	for pos := 0; pos < len(prompt); {
		end := pos + min(width, len(prompt)-pos)
		active := ctx
		if end-pos > 1 {
			active = tileCtx
		}
		logits, err = step(active, state, prompt[pos:end], pos, end == len(prompt) && maxNew > 0)
		pos = end
		if err != nil {
			return nil, err
		}
	}
	for i := range maxNew {
		next := sampleToken(s, logits, out)
		out = append(out, next)
		if gc.Stop(next, s) {
			break
		}
		// No consumer can observe state after the final sample. Keep the
		// validation normally performed by the next step.
		if i+1 == maxNew {
			if next < 0 || next >= vocab {
				return nil, fmt.Errorf("nlp: token %d outside vocab %d", next, vocab)
			}
			break
		}
		logits, err = step(ctx, state, out[len(out)-1:], len(out)-1, true)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// promptCPU binds synchronous CPU kernels to a single request's scratch
// allocator. The context is used only for multi-row prompt tiles.
type promptCPU struct {
	backend.Backend
	device   tensor.Device
	work     f32Workspace
	capacity int
}

func newPromptContext(ctx *backend.Context, capacity int) *backend.Context {
	p := &promptCPU{Backend: ctx.Backend, capacity: capacity}
	p.device = tensor.NewCPUDevice(&p.work)
	return ctx.WithBackend(p)
}

func (p *promptCPU) Device() tensor.Device { return p.device }

func promptWorkspace(ctx *backend.Context) *promptCPU {
	if ctx == nil {
		return nil
	}
	p, _ := ctx.Backend.(*promptCPU)
	return p
}

// Only the private residual, cache and tile angles survive a layer.
func resetPromptLayer(ctx *backend.Context, x *tensor.Tensor) {
	if p := promptWorkspace(ctx); p != nil {
		p.work.blockSize = min(1<<16, 4*x.Numel())
		p.work.reset()
	}
}

func addDecodeResidual(ctx *backend.Context, x, y *tensor.Tensor) (*tensor.Tensor, error) {
	if promptWorkspace(ctx) == nil || !x.Shape().Equal(y.Shape()) {
		return exec1(ctx, backend.OpAdd, nil, x, y)
	}
	dst := x.Storage().F32()[x.Offset():][:x.Numel()]
	for i, v := range y.Storage().F32()[y.Offset():][:len(dst)] {
		dst[i] += v
	}
	return x, nil
}

// Allocate persistent cache storage before appending any temporary rows.
// Otherwise rowBuf would inherit the layer allocator from k and v.
func (b *kvBufs) appendPromptKV(ctx *backend.Context, K, V []*tensor.Tensor, l int, k, v *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
	if p := promptWorkspace(ctx); p != nil {
		if b.k == nil {
			b.k = make([]rowBuf, len(K))
			b.v = make([]rowBuf, len(V))
		}
		if b.k[l].buf == nil {
			b.k[l].buf = tensor.New(tensor.F32, tensor.Shape{p.capacity, k.Shape()[1]})
			b.v[l].buf = tensor.New(tensor.F32, tensor.Shape{p.capacity, v.Shape()[1]})
		}
	}
	return b.appendKV(K, V, l, k, v)
}
