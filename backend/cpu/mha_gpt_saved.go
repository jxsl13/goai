package cpu

import (
	"math/bits"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Keep retained probabilities separate from the short-lived GEMM scratch.
var gptAttentionRowsPool [bits.UintSize]sync.Pool

func acquireGPTAttentionRows(n, remaining int) *[]float32 {
	pool := &gptAttentionRowsPool[bits.Len(uint(n-1))]
	if data, ok := pool.Get().(*[]float32); ok {
		if cap(*data) >= n && cap(*data) <= remaining {
			*data = (*data)[:n]
			return data
		}
	}
	rows := make([]float32, n)
	return &rows
}

// A scope belongs to one private GPT forward and backward pass.
type gptAttentionBackend struct {
	*Backend
	saved        map[gptAttentionKey]*gptSavedAttention
	elements     int
	heapElements int
	limit        int
	mapRows      func(int, bool) (*[]float32, func())
}

type gptAttentionKey struct {
	q, k, v *tensor.Tensor
	attrs   backend.AttnAttrs
}

type gptSavedAttention struct {
	data           *[]float32
	releaseMapping func()
	headCells      int
	firstBand      int
}

func (b *gptAttentionBackend) retain(q, k, v *tensor.Tensor, attrs backend.AttnAttrs, g mhaGeo) *gptSavedAttention {
	// Forward bands must divide the retained backward-band layout.
	if !mhaAcceleratedBand(g) || mhaBandAccelerateView == nil || g.sq < 1024 || g.sq != g.sk ||
		mhaBwdBandRows%mhaFwdBandRows != 0 || attrs.Scale != 1 {
		return nil
	}
	key := gptAttentionKey{q, k, v, attrs}
	if old := b.take(key); old != nil {
		b.release(old)
		return nil
	}
	bands := g.sq / mhaBwdBandRows
	headCells := mhaCausalBandRowOffset(bands) * mhaBwdBandRows
	remaining := b.limit - b.elements
	available := remaining / g.heads
	// If a full layer does not fit, keep its final bands. They have
	// the longest causal prefixes and cost the most to recompute.
	firstBand := 0
	for headCells > available && firstBand < bands {
		firstBand++
		headCells -= firstBand * mhaBwdBandRows * mhaBwdBandRows
	}
	if headCells == 0 || headCells > available {
		return nil
	}
	count := g.heads * headCells
	var data *[]float32
	var releaseMapping func()
	if b.mapRows != nil {
		data, releaseMapping = b.mapRows(count, firstBand != 0)
	}
	if data == nil {
		if firstBand != 0 {
			return nil
		}
		data = acquireGPTAttentionRows(count, remaining)
		b.heapElements += cap(*data)
	}
	saved := &gptSavedAttention{data: data, releaseMapping: releaseMapping, headCells: headCells, firstBand: firstBand}
	if b.saved == nil {
		b.saved = make(map[gptAttentionKey]*gptSavedAttention)
	}
	b.saved[key] = saved
	b.elements += cap(*data)
	return saved
}

func (b *gptAttentionBackend) take(key gptAttentionKey) *gptSavedAttention {
	saved := b.saved[key]
	if saved != nil {
		delete(b.saved, key)
	}
	return saved
}

func (b *gptAttentionBackend) release(saved *gptSavedAttention) {
	capacity := cap(*saved.data)
	b.elements -= capacity
	if saved.releaseMapping != nil {
		saved.releaseMapping()
	} else {
		b.heapElements -= capacity
		gptAttentionRowsPool[bits.Len(uint(capacity-1))].Put(saved.data)
	}
	saved.data, saved.releaseMapping = nil, nil
}

// UsesHeapAttentionStorage reports whether the scope has retained probabilities
// on the Go heap.
func (b *gptAttentionBackend) UsesHeapAttentionStorage() bool { return b.heapElements != 0 }

func (b *gptAttentionBackend) close() {
	for key, saved := range b.saved {
		b.release(saved)
		delete(b.saved, key)
	}
}

func (p *gptSavedAttention) complete() bool { return p != nil && p.firstBand == 0 }

func (p *gptSavedAttention) hasRows(start int) bool {
	return p != nil && start/mhaBwdBandRows >= p.firstBand
}

func (p *gptSavedAttention) rows(h, start, count int) ([]float32, int) {
	if !p.hasRows(start) {
		return nil, 0
	}
	band := start / mhaBwdBandRows
	width := (band + 1) * mhaBwdBandRows
	base := h*p.headCells + (mhaCausalBandRowOffset(band)-mhaCausalBandRowOffset(p.firstBand))*mhaBwdBandRows + (start-band*mhaBwdBandRows)*width
	return (*p.data)[base : base+count*width], width
}
