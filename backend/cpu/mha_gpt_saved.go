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
	mapRows      func(int) (*[]float32, func())
}

type gptAttentionKey struct {
	q, k, v *tensor.Tensor
	attrs   backend.AttnAttrs
}

type gptSavedAttention struct {
	data      *[]float32
	unmap     func()
	headCells int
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
	if g.heads > remaining/headCells {
		return nil
	}
	count := g.heads * headCells
	var data *[]float32
	var unmap func()
	if b.mapRows != nil {
		data, unmap = b.mapRows(count)
	}
	if data == nil {
		data = acquireGPTAttentionRows(count, remaining)
		b.heapElements += cap(*data)
	}
	saved := &gptSavedAttention{data: data, unmap: unmap, headCells: headCells}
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
	if saved.unmap != nil {
		saved.unmap()
	} else {
		b.heapElements -= capacity
		gptAttentionRowsPool[bits.Len(uint(capacity-1))].Put(saved.data)
	}
	saved.data, saved.unmap = nil, nil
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

func (p *gptSavedAttention) rows(h, start, count int) ([]float32, int) {
	band := start / mhaBwdBandRows
	width := (band + 1) * mhaBwdBandRows
	base := h*p.headCells + mhaCausalBandRowOffset(band)*mhaBwdBandRows + (start-band*mhaBwdBandRows)*width
	return (*p.data)[base : base+count*width], width
}
