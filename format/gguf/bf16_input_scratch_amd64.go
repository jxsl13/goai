package gguf

import "sync"

const rawBF16ScratchMaxElements = 1 << 16

type rawBF16Scratch struct {
	values []float64
}

var rawBF16ScratchPool = sync.Pool{
	New: func() any { return new(rawBF16Scratch) },
}

func widenRawBF16Input(input []float32) ([]float64, *rawBF16Scratch) {
	n := len(input)
	var holder *rawBF16Scratch
	var values []float64
	if n <= rawBF16ScratchMaxElements {
		holder = rawBF16ScratchPool.Get().(*rawBF16Scratch)
		if cap(holder.values) < n {
			holder.values = make([]float64, n)
		}
		values = holder.values[:n]
	} else {
		values = make([]float64, n)
	}
	for i, value := range input {
		values[i] = float64(value)
	}
	return values, holder
}

func (holder *rawBF16Scratch) release() {
	if holder != nil {
		rawBF16ScratchPool.Put(holder)
	}
}
