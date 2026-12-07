package cpu

import (
	"math"
	"sort"

	"github.com/jxsl13/goai/backend"
)

// A scope belongs to one private GPT forward and backward pass.
type gptAttentionF64Backend struct {
	*Backend
	saved     map[gptAttentionKey]*gptSavedF64Attention
	remaining int
}

type gptSavedF64Attention struct {
	data                []float64
	firstRow, headCells int
}

func mhaF64CacheableLength(seq int) bool {
	return seq >= 128 && seq < math.MaxInt && seq <= math.MaxInt/(seq+1)
}

func mhaCausalRowOffset(i int) int { return i * (i + 1) / 2 }

func (p *gptSavedF64Attention) row(head, i int) []float64 {
	if p == nil || i < p.firstRow {
		return nil
	}
	start := head*p.headCells + (mhaCausalRowOffset(i) - mhaCausalRowOffset(p.firstRow))
	return p.data[start : start+i+1]
}

func (b *gptAttentionF64Backend) retain(key gptAttentionKey, geo mhaGeo, q, k []float64) *gptSavedF64Attention {
	if !mhaF64CacheableLength(geo.sq) || geo.sq != geo.sk || !geo.causal ||
		geo.window != 0 || geo.slopes != nil || !(geo.scale > 0 && geo.scale <= 1) {
		return nil
	}
	if old := b.take(key); old != nil {
		return nil
	}
	if b.remaining/geo.heads < geo.sq || !mhaBoundedF64Inputs(q[:geo.sq*geo.dm], k[:geo.sk*geo.kvDM]) {
		return nil
	}
	// The final causal rows have the largest key ranges and cost the most
	// to recompute. Store just the valid weights for each retained row.
	end := mhaCausalRowOffset(geo.sq)
	available := b.remaining / geo.heads
	first := sort.Search(geo.sq, func(i int) bool {
		return end-mhaCausalRowOffset(i) <= available
	})
	cells := end - mhaCausalRowOffset(first)
	data := make([]float64, cells*geo.heads)
	saved := &gptSavedF64Attention{data: data, firstRow: first, headCells: cells}
	b.saved[key] = saved
	b.remaining -= len(data)
	return saved
}

func (b *gptAttentionF64Backend) take(key gptAttentionKey) *gptSavedF64Attention {
	saved := b.saved[key]
	if saved != nil {
		delete(b.saved, key)
		b.remaining += len(saved.data)
	}
	return saved
}

// GPTAttentionScopeF64 retains exact causal probabilities during one GPT
// evaluation. Its cleanup discards probabilities left over after backward.
func (b *Backend) GPTAttentionScopeF64(ctx *backend.Context, seq, maxBytes int) (backend.Backend, func()) {
	if b != std || ctx == nil || ctx.Backend != b || !mhaF64CacheableLength(seq) || maxBytes/8 < seq {
		return nil, nil
	}
	scope := &gptAttentionF64Backend{
		Backend: b, remaining: maxBytes / 8,
		saved: make(map[gptAttentionKey]*gptSavedF64Attention),
	}
	return scope, func() {
		clear(scope.saved)
		scope.remaining = 0
	}
}
