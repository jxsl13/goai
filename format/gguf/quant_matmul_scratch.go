package gguf

import "sync"

// Decoders and fused projections overwrite the entire part of the scratch
// buffer that they consume. Oversized buffers are used for one call only.
const maxQuantScratchFloats = 65_536

type quantScratch struct {
	values []float32
}

var quantScratchPool = sync.Pool{
	New: func() any { return new(quantScratch) },
}

func borrowQuantScratch(n int) ([]float32, *quantScratch) {
	if n > maxQuantScratchFloats {
		return make([]float32, n), nil
	}
	holder := quantScratchPool.Get().(*quantScratch)
	if cap(holder.values) < n {
		holder.values = make([]float32, n)
	}
	return holder.values[:n], holder
}

func releaseQuantScratch(holder *quantScratch) {
	if holder == nil {
		return
	}
	holder.values = holder.values[:0]
	quantScratchPool.Put(holder)
}
