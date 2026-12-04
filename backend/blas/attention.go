//go:build blas && cgo && (darwin || linux)

package blas

/*
#include <stddef.h>
#cgo linux LDFLAGS: -lm
int host_blas_attention(const float *q, const void *k, const void *v, float *out,
                        double *scratch, const double *slopes, int keys, int heads,
                        int kv_heads, int dim, int key_stride, int value_stride,
                        int head_block, int key_block, double scale, size_t packed_head_stride);
*/
import "C"

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var attentionScratch = sync.Pool{New: func() any { return new([]float64) }}

func attention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if out := decodeAttention(ctx, in, attrs); out != nil {
		return []*tensor.Tensor{out}, nil
	}
	return ordinaryAttention(ctx, in, attrs)
}

func ordinaryAttention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	cpu, _ := backend.Get(backend.CPU)
	kernel, _ := cpu.Kernel(backend.OpMHA, tensor.F32)
	return kernel(ctx.WithBackend(cpu), in, attrs)
}

// decodeAttention treats query heads that share a KV head as the rows of
// two DGEMMs. Tiling both heads and keys bounds scratch independently of
// the full attention matrix.
func decodeAttention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) *tensor.Tensor {
	return decodeAttentionWithCache(ctx, in, attrs, nil)
}

func decodeAttentionWithCache(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs, cache *attentionCache) *tensor.Tensor {
	if len(in) != 3 {
		return nil
	}
	q, k, v := in[0], in[1], in[2]
	for _, t := range in {
		if t.Ndim() != 2 || t.Dtype() != tensor.F32 || t.Strides()[1] != 1 {
			return nil
		}
	}
	a, _ := attrs.(backend.AttnAttrs)
	a = a.WithDefaults()
	width, keys := q.Shape()[1], k.Shape()[0]
	if a.Batch != 1 || q.Shape()[0] != 1 || a.Heads <= 0 || a.KVHeads <= 0 ||
		width == 0 || width%a.Heads != 0 || a.Heads%a.KVHeads != 0 ||
		!v.Shape().Equal(k.Shape()) || max(width, keys) > math.MaxInt32 {
		return nil
	}
	dim := width / a.Heads
	if k.Shape()[1] != a.KVHeads*dim {
		return nil
	}
	for _, t := range in[1:] {
		if t.Strides()[0] < t.Shape()[1] || t.Strides()[0] > math.MaxInt32 {
			return nil
		}
	}
	visible := keys
	if a.Window > 0 {
		visible = min(visible, a.Window)
	}
	rep := a.Heads / a.KVHeads
	workSize := int64(visible) * int64(width)
	// Short parallel reductions and ordinary multi-head attention have
	// too little shared work to pay for packing into the native library.
	if visible < 16 || rep < 4 || (cache == nil && runtime.GOMAXPROCS(0) > 1 && workSize < 1<<19) {
		return nil
	}
	scale := a.Scale / math.Sqrt(float64(dim))
	if !(math.Abs(scale) <= math.MaxFloat32) {
		return nil
	}
	if runtime.GOOS == "linux" && runtime.GOARCH == "arm64" && dim <= 64 && int64(visible)*int64(rep) < 512 {
		return nil
	}
	workers := min(a.KVHeads, nativeAttentionWorkers(runtime.GOMAXPROCS(0)))
	if workers == 0 {
		return nil
	}
	grain := int64(1 << 16)
	if cache != nil {
		if !cache.update(k, v, a.KVHeads, dim, keys-visible) || cache.lastInvalid > keys-visible {
			return nil
		}
		grain = 1 << 15
	}
	workers = int(min(int64(workers), max(int64(1), workSize/grain)))
	block := min(16, rep)
	// Keep the converted key/value tile around 1 MiB for one worker or
	// 256 KiB for each concurrent worker on the M2 Pro.
	packedElements := 128 << 10
	if workers > 1 {
		packedElements = 32 << 10
	}
	tile := min(visible, max(1, packedElements/dim))
	packedSize := int64(tile) * int64(dim)
	if cache != nil {
		tile = min(visible, 256)
		packedSize = 0
	}
	size := packedSize + int64(block)*(int64(tile)+2*int64(dim)+2)
	if size > int64(math.MaxInt/8) {
		return nil
	}
	var slopes []float64
	if a.ALiBi {
		slopes = backend.ALiBiSlopes(a.Heads)
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, q.Shape())
	var failed atomic.Bool
	work := func(lo, hi int) {
		first, last := lo*a.KVHeads/workers, hi*a.KVHeads/workers
		buffer := attentionScratch.Get().(*[]float64)
		defer attentionScratch.Put(buffer)
		n := int(size)
		if cap(*buffer) < n {
			*buffer = make([]float64, n)
		} else {
			*buffer = (*buffer)[:n]
		}
		row := func(t *tensor.Tensor, i, column int) *C.float {
			return (*C.float)(unsafe.Pointer(&t.Storage().F32()[t.Offset()+i*t.Strides()[0]+column]))
		}
		h := first * rep
		var bias *C.double
		if slopes != nil {
			bias = (*C.double)(unsafe.Pointer(&slopes[h]))
		}
		var key, value unsafe.Pointer
		var headStride C.size_t
		if cache != nil {
			stride := cache.capacity * dim
			offset := first*stride + (keys-visible-cache.first)*dim
			key, value = unsafe.Pointer(&cache.k[offset]), unsafe.Pointer(&cache.v[offset])
			headStride = C.size_t(stride)
		} else {
			key, value = unsafe.Pointer(row(k, keys-visible, first*dim)), unsafe.Pointer(row(v, keys-visible, first*dim))
		}
		if C.host_blas_attention(row(q, 0, h*dim), key, value,
			row(out, 0, h*dim), (*C.double)(unsafe.Pointer(unsafe.SliceData(*buffer))), bias,
			C.int(visible), C.int((last-first)*rep), C.int(last-first), C.int(dim),
			C.int(k.Strides()[0]), C.int(v.Strides()[0]), C.int(block), C.int(tile), C.double(scale), headStride) == 0 {
			failed.Store(true)
		}
	}
	if workers == 1 {
		work(0, 1)
	} else {
		parallel.Rows(workers, work)
	}
	if failed.Load() {
		return nil
	}
	return out
}
