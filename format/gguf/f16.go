package gguf

import (
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// dequantF16 partitions large, independent output spans across the worker pool.
func dequantF16(shape tensor.Shape, raw []byte) *tensor.Tensor {
	out := tensor.New(tensor.F32, shape)
	dst := out.Storage().F32()
	const grain = 1 << 19
	if len(dst) <= grain {
		half.WidenF16LE(dst, raw)
		return out
	}
	workers := min(runtime.GOMAXPROCS(0), (len(dst)-1)/grain+1)
	parallel.Rows(workers, func(lo, hi int) {
		size, extra := len(dst)/workers, len(dst)%workers
		first, end := lo*size+min(lo, extra), hi*size+min(hi, extra)
		half.WidenF16LE(dst[first:end], raw[2*first:2*end])
	})
	return out
}
