package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
)

type gemmaTextPrefill struct {
	state, normed []float32
	rotary        [2][]rotaryPhase
}

func (m *quantGemmaText) prefill(ctx *backend.Context, st *gemmaTextDecode, work *gemmaTextPrefill, tokens []int) error {
	rows := len(tokens)
	size := rows * m.dim
	work.state = slices.Grow(work.state[:0], size)[:size]
	work.normed = slices.Grow(work.normed[:0], size)[:size]
	state, normed := work.state, work.normed
	if err := m.embedding.GatherRowsF32(state, tokens); err != nil {
		return err
	}
	scale := float32(math.Sqrt(float64(m.dim)))
	for i := range state {
		state[i] *= scale
	}
	var rotaryReady [2]bool
	for i := range m.layers {
		l := &m.layers[i]
		mode := 0
		if l.attention.window > 0 {
			mode = 1
		}
		if !rotaryReady[mode] {
			rope := slices.Grow(work.rotary[mode][:0], rows)[:rows]
			for j := range rows {
				rope[j].set(l.attention.frequencies, st.position+j)
			}
			work.rotary[mode] = rope
			rotaryReady[mode] = true
		}
		if err := m.decodeLayer(ctx, st, l, &st.cache[i], work.rotary[mode], state, normed, i == len(m.layers)-1); err != nil {
			return fmt.Errorf("nlp: Gemma text prefill layer %d: %w", i, err)
		}
	}
	st.position += rows
	return nil
}

// prefillPrefix updates the cache without evaluating the vocabulary head.
// The portion beyond the first local ring wrap advances a row at a time.
func (m *quantGemmaText) prefillPrefix(ctx *backend.Context, st *gemmaTextDecode, tokens []int) error {
	batchEnd := len(tokens)
	for _, l := range m.layers {
		if l.attention.window > 0 {
			batchEnd = min(batchEnd, max(0, l.attention.window-st.position))
		}
	}
	var prefill gemmaTextPrefill
	offset := 0
	for offset < batchEnd {
		count := min(batchEnd-offset, 64)
		if count < 2 {
			break
		}
		if err := m.prefill(ctx, st, &prefill, tokens[offset:offset+count]); err != nil {
			return err
		}
		offset += count
	}
	st.routedRows = gemma4RoutedRows{}
	for _, token := range tokens[offset:] {
		if _, err := m.decode(ctx, st, token, false); err != nil {
			return err
		}
	}
	return nil
}
