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
	state := newState()
	out := slices.Clone(prompt)
	var logits *tensor.Tensor
	var err error
	for pos := 0; pos < len(prompt); {
		end := pos + min(width, len(prompt)-pos)
		logits, err = step(ctx, state, prompt[pos:end], pos, end == len(prompt) && maxNew > 0)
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
