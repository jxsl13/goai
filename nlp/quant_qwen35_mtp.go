package nlp

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// WithMTP enables one-token multi-token prediction in [QuantQwen35.Generate]
// when the checkpoint contains a single embedded draft block. The ordinary
// decoder verifies each prediction before the configured sampler can emit it.
// Checkpoints without embedded draft weights use ordinary decoding.
func WithMTP() GenerateOption { return func(c *generation.Config) { c.MTP = true } }

type qwen35MTP struct {
	decoder                   QuantQwen35
	merge                     *nn.QuantLinear
	embeddingNorm, hiddenNorm []float32
}

type qwen35DraftState struct {
	decode *Qwen35DecodeState
	merge  nn.QuantProjectionWorkspace
	prev   []float32
	pairs  []float32
}

// advance pairs each token embedding with the preceding target residual.
func (m *qwen35MTP) advance(ctx *backend.Context, st *qwen35DraftState, tokens []int, targetRows []float32, wantLogits bool) ([]float32, error) {
	c := m.decoder.Config
	embeddings, err := m.decoder.embedRows(st.decode, tokens)
	if err != nil {
		return nil, err
	}
	pairs := qwen35Scratch(&st.pairs, 2*len(embeddings))
	for i := range tokens {
		j := i * c.Dim
		e, h := pairs[2*j:2*j+c.Dim], pairs[2*j+c.Dim:2*(j+c.Dim)]
		rmsNormInto(e, embeddings[j:j+c.Dim], m.embeddingNorm, c.Eps)
		rmsNormInto(h, st.prev, m.hiddenNorm, c.Eps)
		if len(targetRows) != 0 {
			copy(st.prev, targetRows[j:j+c.Dim])
		}
	}
	x, err := qwen35Project(ctx, &st.merge, m.merge, tensor.WrapFloat32(tensor.Shape{len(tokens), 2 * c.Dim}, pairs))
	if err != nil {
		return nil, err
	}
	if err := m.decoder.forwardRows(ctx, st.decode, x, !wantLogits, nil); err != nil {
		return nil, err
	}
	if !wantLogits {
		return nil, nil
	}
	return m.decoder.projectLogits(ctx, st.decode, x[len(x)-c.Dim:])
}

func (m *QuantQwen35) generateMTP(ctx *backend.Context, prompt []int, maxNew int, sampler TokenSampler, cfg generation.Config) ([]int, error) {
	st, checkpoint := m.NewDecodeState(), m.NewDecodeState()
	draft := qwen35DraftState{decode: m.mtp.decoder.NewDecodeState(), prev: make([]float32, m.Config.Dim)}
	dim, vocab := m.Config.Dim, m.Config.Vocab
	out := append([]int(nil), prompt...)
	var last []float32
	for start := 0; start < len(prompt); {
		end := min(start+qwen35PrefillRows, len(prompt))
		tokens := prompt[start:end]
		x, err := m.embedRows(st, tokens)
		if err != nil {
			return nil, err
		}
		if err := m.forwardRows(ctx, st, x, false, nil); err != nil {
			return nil, err
		}
		if _, err := m.mtp.advance(ctx, &draft, tokens, x, false); err != nil {
			return nil, err
		}
		last = x[len(x)-dim:]
		start = end
	}
	logits, err := m.projectLogits(ctx, st, last)
	if err != nil {
		return nil, err
	}
	next := sampleToken(sampler, tensor.WrapFloat32(tensor.Shape{1, vocab}, logits), out)
	for len(out)-len(prompt) < maxNew {
		out = append(out, next)
		if cfg.Stop(next, sampler) || len(out)-len(prompt) == maxNew {
			break
		}
		guessLogits, err := m.mtp.advance(ctx, &draft, []int{next}, nil, true)
		if err != nil {
			return nil, err
		}
		guess := sampling.Argmax(guessLogits)
		// The pending token is already committed to the output. Save its
		// recurrent state during verification so a rejected guess needs no replay.
		x, err := m.embedRows(st, []int{next, guess})
		if err != nil {
			return nil, err
		}
		if err := m.forwardRows(ctx, st, x, false, checkpoint); err != nil {
			return nil, err
		}
		logits, err := m.projectLogits(ctx, st, x)
		if err != nil {
			return nil, err
		}
		next = sampleToken(sampler, tensor.WrapFloat32(tensor.Shape{1, vocab}, logits[:vocab]), out)
		if next != guess {
			m.restoreFirstMTPRow(st, checkpoint)
			copy(draft.prev, x[:dim])
			continue
		}
		out = append(out, guess)
		if cfg.Stop(guess, sampler) || len(out)-len(prompt) == maxNew {
			break
		}
		// Advance the draft cache with target residuals at the accepted position.
		copy(draft.prev, x[:dim])
		if _, err := m.mtp.advance(ctx, &draft, []int{guess}, x[dim:], false); err != nil {
			return nil, err
		}
		next = sampleToken(sampler, tensor.WrapFloat32(tensor.Shape{1, vocab}, logits[vocab:]), out)
	}
	return out, nil
}

func (m *QuantQwen35) restoreFirstMTPRow(st, checkpoint *Qwen35DecodeState) {
	st.pos--
	kv := st.pos * m.Config.KVHeads * m.Config.HeadDim
	for l, recurrent := range m.Config.Recurrent {
		if recurrent {
			st.conv[l], checkpoint.conv[l] = checkpoint.conv[l], st.conv[l]
			st.ssm[l], checkpoint.ssm[l] = checkpoint.ssm[l], st.ssm[l]
		} else {
			st.k[l], st.v[l] = st.k[l][:kv], st.v[l][:kv]
		}
	}
}
