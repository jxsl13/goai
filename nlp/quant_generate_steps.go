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
	gc := generation.Resolve(opts)
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	ctx := backend.NewContext()
	state := newState()
	out := slices.Clone(prompt)
	var logits *tensor.Tensor
	var err error
	for pos, token := range prompt {
		logits, err = step(ctx, state, token, pos, pos == len(prompt)-1 && maxNew > 0)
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
		logits, err = step(ctx, state, next, len(out)-1, true)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
