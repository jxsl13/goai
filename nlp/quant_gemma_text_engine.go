package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
)

// OpenEagerDecode binds Gemma text to a backend and a private sequence state.
func (m *quantGemmaText) OpenEagerDecode(ctx *backend.Context, limit int) (*generation.EagerDecode, error) {
	if limit < 0 || limit > m.context {
		return nil, fmt.Errorf("nlp: Gemma text context limit %d outside [0,%d]", limit, m.context)
	}
	if limit == 0 {
		limit = m.context
	}
	vocab := m.embedding.Shape[0]
	var state *gemmaTextDecode
	closed := false
	step := func(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
		if closed {
			return fmt.Errorf("nlp: Gemma text decoder is closed")
		}
		if len(tokens) == 0 || pos < 0 || len(tokens) > limit || pos > limit-len(tokens) {
			return fmt.Errorf("nlp: Gemma text step of %d tokens at %d exceeds context %d", len(tokens), pos, limit)
		}
		rows := len(tokens)
		if lastOnly {
			rows = 1
		}
		if !cacheOnly && (rows > len(out)/vocab || len(out) != rows*vocab) {
			return fmt.Errorf("nlp: Gemma text logits buffer length %d does not fit %d rows", len(out), rows)
		}
		if pos == 0 {
			state = m.newDecode()
		} else if state == nil || state.position != pos {
			return fmt.Errorf("nlp: Gemma text cache needs the next position or a restart at zero, got %d", pos)
		}
		if err := m.eagerStep(ctx, state, tokens, lastOnly, cacheOnly, out, vocab); err != nil {
			state = nil
			return err
		}
		return nil
	}
	closeDecode := func() error {
		closed = true
		state = nil
		return m.Close()
	}
	return &generation.EagerDecode{Vocab: vocab, Context: limit, Step: step, Close: closeDecode}, nil
}

func (m *quantGemmaText) eagerStep(ctx *backend.Context, state *gemmaTextDecode, tokens []int, lastOnly, cacheOnly bool, out []float32, vocab int) error {
	if cacheOnly {
		return m.prefillPrefix(ctx, state, tokens)
	}
	if lastOnly {
		last := len(tokens) - 1
		if err := m.prefillPrefix(ctx, state, tokens[:last]); err != nil {
			return err
		}
		tokens = tokens[last:]
	}
	for i, token := range tokens {
		logits, err := m.decode(ctx, state, token, true)
		if err != nil {
			return err
		}
		copy(out[i*vocab:][:vocab], gemmaTextData(logits))
	}
	return nil
}
