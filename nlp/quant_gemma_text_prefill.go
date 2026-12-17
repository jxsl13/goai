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
	window        gemmaTextCache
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
		cache := &st.cache[i]
		cachePos := st.position
		window := l.attention.window
		width := l.attention.kvHeads * l.attention.width
		wrapped := window > 0 && rows > 1 && st.position+rows > window
		if wrapped {
			// Each query in the tile needs a different window. Stage the
			// first query's history in time order before appending the tile.
			cachePos = min(st.position, window-1)
			work.window.key = gemmaWindowPrefix(work.window.key, cache.key, st.position, cachePos, window, width)
			work.window.value = gemmaWindowPrefix(work.window.value, cache.value, st.position, cachePos, window, width)
			cache = &work.window
		}
		if err := m.decodeLayer(ctx, st, l, cache, cachePos, work.rotary[mode], state, normed, i == len(m.layers)-1); err != nil {
			return fmt.Errorf("nlp: Gemma text prefill layer %d: %w", i, err)
		}
		if wrapped {
			ring := &st.cache[i]
			ring.key = gemmaCommitWindow(ring.key, cache.key[cachePos*width:], st.position+rows, window, width)
			ring.value = gemmaCommitWindow(ring.value, cache.value[cachePos*width:], st.position+rows, window, width)
		}
	}
	st.position += rows
	return nil
}

// Read the most recent past rows of the physical ring in chronological order.
func gemmaWindowPrefix(dst, ring []float32, pos, past, window, width int) []float32 {
	start := (pos - past) % window
	first := min(past, window-start)
	dst = append(dst[:0], ring[start*width:(start+first)*width]...)
	return append(dst, ring[:(past-first)*width]...)
}

// Copy newly computed rows back into their decode slots. A tile wider than the
// window can drop early rows once all its attention outputs have been computed.
func gemmaCommitWindow(ring, data []float32, end, window, width int) []float32 {
	size := window * width
	ring = slices.Grow(ring, size-len(ring))[:size]
	rows := min(len(data)/width, window)
	data = data[len(data)-rows*width:]
	start := (end - rows) % window
	n := copy(ring[start*width:], data)
	copy(ring, data[n:])
	return ring
}

// prefillPrefix updates the cache without evaluating the vocabulary head.
func (m *quantGemmaText) prefillPrefix(ctx *backend.Context, st *gemmaTextDecode, tokens []int) error {
	var prefill gemmaTextPrefill
	for len(tokens) > 1 {
		count := min(len(tokens), 64)
		if err := m.prefill(ctx, st, &prefill, tokens[:count]); err != nil {
			return err
		}
		tokens = tokens[count:]
	}
	st.routedRows = gemma4RoutedRows{}
	if len(tokens) == 1 {
		_, err := m.decode(ctx, st, tokens[0], false)
		return err
	}
	return nil
}
