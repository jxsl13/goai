//go:build blas && cgo && (darwin || linux)

package blas

/*
#include <stdint.h>
int host_prefill_safe(const float *q, int qr, int qw, int qs, const float *k,
                      const float *v, int kr, int kw, int ks, int vs, double qk_limit,
                      double v_limit, int first, int end, int workers);
int host_prefill_parallel(void);
void host_prefill(const float *q, const float *k, const float *v, float *out,
                  float *scratch, int queries, int keys, int heads, int kv_heads,
                  int dim, int qs, int ks, int vs, int band, int first, int end,
                  int causal, float scale);
*/
import "C"

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var promptScratch = sync.Pool{New: func() any { return new([]float32) }}

// promptAttention handles multi-query float32 attention when the build enables
// native float32 arithmetic. Single-query decoding and other layouts retain
// their existing dispatch.
func promptAttention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if cpu.F32NativeKernelsEnabled() && len(in) == 3 && in[0].Ndim() == 2 && in[0].Shape()[0] >= 32 {
		if out := prefillAttention(ctx, in, attrs); out != nil {
			return []*tensor.Tensor{out}, nil
		}
	}
	return attention(ctx, in, attrs)
}

func prefillAttention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) *tensor.Tensor {
	q, k, v := in[0], in[1], in[2]
	for _, t := range in {
		if t.Ndim() != 2 || t.Dtype() != tensor.F32 || t.Strides()[1] != 1 || t.Strides()[0] < t.Shape()[1] || max(t.Shape()[0], t.Strides()[0]) > math.MaxInt32 {
			return nil
		}
	}
	a, _ := attrs.(backend.AttnAttrs)
	a = a.WithDefaults()
	qr, kr, width := q.Shape()[0], k.Shape()[0], q.Shape()[1]
	if a.Batch <= 0 || qr%a.Batch != 0 || kr%a.Batch != 0 || qr > kr || a.Window > 0 || a.ALiBi ||
		a.Heads <= 0 || a.KVHeads <= 0 || width == 0 || width%a.Heads != 0 || a.Heads%a.KVHeads != 0 || !v.Shape().Equal(k.Shape()) {
		return nil
	}
	dim := width / a.Heads
	if k.Shape()[1] != a.KVHeads*dim {
		return nil
	}
	queries, keys := qr/a.Batch, kr/a.Batch
	if queries < 32 {
		return nil
	}
	// Bound the score workspace to one MiB per worker, plus one inverse sum
	// per query. Very long key ranges use the ordinary attention kernel.
	band := min(128, queries, (256<<10)/keys)
	if band < 8 {
		return nil
	}
	jobs64 := int64(a.Batch) * int64(a.Heads) * int64(1+(queries-1)/band)
	if jobs64 > math.MaxInt32 {
		return nil
	}
	workers := 1
	if C.host_prefill_parallel() != 0 {
		workers = min(runtime.GOMAXPROCS(0), parallel.Workers(), int(jobs64))
	}
	ptr := func(t *tensor.Tensor) *C.float { return (*C.float)(unsafe.Pointer(&t.Storage().F32()[t.Offset()])) }
	scale := a.Scale / math.Sqrt(float64(dim))
	qs, ks, vs := C.int(q.Strides()[0]), C.int(k.Strides()[0]), C.int(v.Strides()[0])
	if !(math.Abs(scale) <= math.MaxFloat32) {
		return nil
	}
	// Either operand may be scaled first by SGEMM. The second product
	// accumulates unnormalized weights before the final division.
	qkLimit := math.Sqrt(math.MaxFloat32 / (2 * float64(dim) * max(1, math.Abs(scale))))
	valueLimit := math.MaxFloat32 / (2 * float64(keys))
	var failed atomic.Bool
	out := tensor.NewOn(ctx.Device(), tensor.F32, q.Shape())
	var causal C.int
	if a.Causal {
		causal = 1
	}
	parallel.Rows(workers, func(lo, hi int) {
		// Each worker validates a disjoint range. If any range contains an
		// exceptional value, discard the output and use ordinary attention.
		if C.host_prefill_safe(ptr(q), C.int(qr), C.int(width), qs, ptr(k), ptr(v), C.int(kr), C.int(k.Shape()[1]), ks, vs,
			C.double(qkLimit), C.double(valueLimit), C.int(lo), C.int(hi), C.int(workers)) == 0 {
			failed.Store(true)
			return
		}
		buf := promptScratch.Get().(*[]float32)
		defer promptScratch.Put(buf)
		size := band * (keys + 1)
		if cap(*buf) < size {
			*buf = make([]float32, size)
		}
		C.host_prefill(ptr(q), ptr(k), ptr(v), ptr(out), (*C.float)(unsafe.Pointer(unsafe.SliceData(*buf))),
			C.int(queries), C.int(keys), C.int(a.Heads), C.int(a.KVHeads), C.int(dim), qs, ks, vs, C.int(band),
			C.int(int64(lo)*jobs64/int64(workers)), C.int(int64(hi)*jobs64/int64(workers)), causal, C.float(scale))
	})
	if failed.Load() {
		return nil
	}
	return out
}
