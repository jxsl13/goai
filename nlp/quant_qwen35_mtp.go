package nlp

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// WithMTP enables one-token multi-token prediction in [QuantQwen35.Generate]
// and in the Qwen3.5 Metal decoder's greedy generation path when a checkpoint
// contains a single embedded draft block. The target verifies each prediction
// before emitting it. Checkpoints without embedded draft weights use ordinary decoding.
func WithMTP() GenerateOption { return func(c *generation.Config) { c.MTP = true } }

// Qwen35MTP holds the embedded prediction block and its input merge weights.
// Decoder contains the full-attention block, embedding and output head.
type Qwen35MTP struct {
	Decoder       QuantQwen35     // one attention block with its embedding and output head
	Merge         *nn.QuantLinear // projects concatenated embedding and residual to model width
	EmbeddingNorm []float32       // gain for the next token's embedding
	HiddenNorm    []float32       // gain for the previous token's target residual
}

// MTP returns the checkpoint's draft weights for use by a device decoder.
// The weights share the checkpoint lifetime of m.
func (m *QuantQwen35) MTP() (*Qwen35MTP, error) { return m.mtp, m.mtpErr }

type qwen35DraftState struct {
	decode *Qwen35DecodeState
	merge  qwen35ProjectionWorkspace
	prev   []float32
	pairs  []float32
}

// advance pairs each token embedding with the preceding target residual.
func (m *Qwen35MTP) advance(ctx *backend.Context, st *qwen35DraftState, tokens []int, targetRows []float32, wantLogits bool) ([]float32, error) {
	c := m.Decoder.Config
	embeddings, err := m.Decoder.embedRows(st.decode, tokens)
	if err != nil {
		return nil, err
	}
	pairs := qwen35Scratch(&st.pairs, 2*len(embeddings))
	for i := range tokens {
		j := i * c.Dim
		e, h := pairs[2*j:2*j+c.Dim], pairs[2*j+c.Dim:2*(j+c.Dim)]
		rmsNormInto(e, embeddings[j:j+c.Dim], m.EmbeddingNorm, c.Eps)
		rmsNormInto(h, st.prev, m.HiddenNorm, c.Eps)
		if len(targetRows) != 0 {
			copy(st.prev, targetRows[j:j+c.Dim])
		}
	}
	x, err := qwen35Project(ctx, &st.merge, m.Merge, tensor.WrapFloat32(tensor.Shape{len(tokens), 2 * c.Dim}, pairs))
	if err != nil {
		return nil, err
	}
	outputRows := 0
	if wantLogits {
		outputRows = len(tokens)
	}
	if err := m.Decoder.forwardRows(ctx, st.decode, x, outputRows, nil); err != nil {
		return nil, err
	}
	if !wantLogits {
		return nil, nil
	}
	return m.Decoder.projectLogits(ctx, st.decode, x[len(x)-c.Dim:], &st.decode.work.logits)
}

func (m *QuantQwen35) generateMTP(ctx *backend.Context, prompt []int, maxNew int, sampler TokenSampler, cfg generation.Config) ([]int, error) {
	cacheRows := qwen35CacheRows(len(prompt), maxNew)
	st, checkpoint := m.newDecodeState(cacheRows), m.NewDecodeState()
	draft := qwen35DraftState{decode: m.mtp.Decoder.newDecodeState(cacheRows), prev: make([]float32, m.Config.Dim)}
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
		if err := m.forwardRows(ctx, st, x, len(tokens), nil); err != nil {
			return nil, err
		}
		if _, err := m.mtp.advance(ctx, &draft, tokens, x, false); err != nil {
			return nil, err
		}
		last = x[len(x)-dim:]
		start = end
	}
	logits, err := m.projectLogits(ctx, st, last, &st.work.logits)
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
		if err := m.forwardRows(ctx, st, x, 2, checkpoint); err != nil {
			return nil, err
		}
		logits, err := m.projectLogits(ctx, st, x, &st.work.logits)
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
