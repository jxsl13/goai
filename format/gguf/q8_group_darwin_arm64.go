//go:build goexperiment.simd

package gguf

import (
	"math"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func init() { q8Group = groupQ8 }

// groupQ8 partitions the combined output width. Each scheduled range
// can straddle matrix boundaries without concatenating weight bytes.
func groupQ8(x *tensor.Tensor, weights []QuantTensor, dst [][]float32) (out [3]*tensor.Tensor, ok bool) {
	m, k := x.Shape()[0], x.Shape()[1]
	if m < 1 || m >= bf16amx.MinKQuantRows || k <= 0 || k%blockElems != 0 || k > math.MaxInt/4/m || x.Device().Kind() != tensor.KindCPU {
		return
	}
	rb, err := byteSize(uint32(Q8_0), k)
	if err != nil || rb <= 0 {
		return
	}
	src := x.Storage().F32()[x.Offset():][:m*k]
	total := 0
	for i, w := range weights {
		if w.GGType != uint32(Q8_0) || len(w.Shape) != 2 || w.Shape[1] != k {
			return
		}
		n := w.Shape[0]
		if n <= 0 || n > math.MaxInt/(m*k)-total || len(w.Data)/rb != n || len(w.Data)%rb != 0 {
			return
		}
		total += n
		if dst != nil {
			if len(dst[i]) != m*n || strided.OverlapF32(dst[i], src) {
				return
			}
			for _, other := range dst[:i] {
				if strided.OverlapF32(dst[i], other) {
					return
				}
			}
			for _, other := range weights {
				if gatherSourceOverlaps(dst[i], other.Data) {
					return
				}
			}
		}
	}
	var buffers [3][]float32
	if dst == nil {
		dst = buffers[:len(weights)]
		for i, w := range weights {
			out[i] = tensor.New(tensor.F32, tensor.Shape{m, w.Shape[0]})
			dst[i] = out[i].Storage().F32()
		}
	}
	qmatmulParallelChunks(total, m*k, func(lo, hi int) {
		first := 0
		for i, w := range weights {
			n := w.Shape[0]
			from, to := max(lo-first, 0), min(hi-first, n)
			if from < to {
				decodeQ8Range(src, w.Data, dst[i], m, n, k, rb, from, to)
			}
			first += n
		}
	})
	for _, v := range dst {
		if !simd.AllFiniteF32(v) {
			return [3]*tensor.Tensor{}, false
		}
	}
	return out, true
}
