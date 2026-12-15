//go:build cgo && (darwin || linux)

package cpuq8k

// #include "kernels.h"
// #include <stdint.h>
// void q5_exact_matvec(const float *x, const uint8_t *weights, float *out, int rows, int blocks);
// void q5_exact_matmat(const float *x, const uint8_t *weights, float *out, int rows, int cols, int blocks, int stride);
// int q5_exact_pack(const uint8_t *raw, uint8_t *packed, size_t blocks, int allow_rebase);
// void q5_exact_unpack(const uint8_t *packed, uint8_t *raw, size_t blocks, int rebased);
// int q5_packed_team(q8k_team *team, const float *x, const uint8_t *weights, float *out, int rows, int blocks, int width, int rebased);
// void q5_packed_matvec(const float *x, const uint8_t *packed, float *out, int rows, int blocks, int rebased);
// void q5_interleave_inputs(const float *x, float *interleaved, int rows, int width);
// void q5_packed_matmat(const float *x, const float *interleaved, const uint8_t *packed, float *out, int rows, int cols, int blocks, int stride, int paired, int rebased);
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// QMatMul accelerates single-row Q5_K using the GGUF CPU reduction order.
func (p provider) QMatMul(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 {
		return nil, backend.ErrQuantUnsupported
	}
	return p.q5Project(x, weight, qt, n, k)
}

// QMatMulStrictBatch shares Q5_K dequantization across input rows while
// retaining the accumulation order of QMatMul for each result.
func (p provider) QMatMulStrictBatch(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] < 2 || x.Shape()[0] > shortI8MMPrefillRows {
		return nil, backend.ErrQuantUnsupported
	}
	return p.q5Project(x, weight, qt, n, k)
}

func (p provider) q5Project(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if qt != uint32(gguf.Q5_K) ||
		x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU || n == 0 || k == 0 {
		return nil, backend.ErrQuantUnsupported
	}
	if n <= 0 || k <= 0 || k%256 != 0 || x.Shape()[1] != k || n > math.MaxInt32 || k > math.MaxInt32 {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection dimensions %d by %d", n, k)
	}
	blocks := k / 256
	stride := blocks * q5RawBlockBytes
	if n > math.MaxInt/stride || len(weight) != n*stride {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection weight size %d", len(weight))
	}
	x = x.Contiguous()
	rows := x.Shape()[0]
	src := x.Storage().F32()[x.Offset():][:rows*k]
	if rows > 1 {
		for _, v := range src {
			if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
				return nil, backend.ErrQuantUnsupported
			}
		}
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, n})
	dst := out.Storage().F32()
	runExactQ5(p.pool, src, weight, dst, rows, n, k, q5Raw)
	return out, nil
}

var q5InputPool = sync.Pool{New: func() any { return new([]float32) }}

func runExactQ5(pool *workerPool, src []float32, weight []byte, dst []float32, rows, n, k int, layout q5Layout) {
	packed, rebased := layout != q5Raw, q5RebaseFlag(layout)
	blocks := k / 256
	stride := blocks * q5RawBlockBytes
	if packed {
		stride = blocks * q5PackedBlockBytes
	}
	workers := min(n, runtime.GOMAXPROCS(0), max(1, n*k/(1<<17)))
	if packed && rows == 1 && pool != nil && workers > 1 {
		limit := min(workers, pool.limit)
		useTeam := pool.enter(limit)
		if useTeam && limit >= 2 {
			team := pool.readLockTeam(limit)
			ok := team != nil && C.q5_packed_team(team, (*C.float)(&src[0]), (*C.uint8_t)(&weight[0]),
				(*C.float)(&dst[0]), C.int(n), C.int(blocks), C.int(limit), rebased) != 0
			pool.mu.RUnlock()
			pool.leave()
			if ok {
				return
			}
		} else {
			pool.leave()
		}
	}
	if pool != nil && workers > 1 {
		pool.parkIdle()
	}
	var interleaved *C.float
	if packed && rows >= 4 {
		fullRows := rows &^ 3
		size := fullRows * k
		scratch := q5InputPool.Get().(*[]float32)
		if cap(*scratch) < size {
			*scratch = make([]float32, size)
		}
		buf := (*scratch)[:size]
		defer q5InputPool.Put(scratch)
		interleaved = (*C.float)(&buf[0])
		C.q5_interleave_inputs((*C.float)(&src[0]), interleaved, C.int(fullRows), C.int(k))
	}
	// Large prompt tiles amortize the split feature pass on the M2 Pro.
	var paired C.int
	if pool != nil && pool.groupLimit > 0 && rows >= 16 {
		paired = 1
	}
	parallel.Rows(workers, func(lo, hi int) {
		first, end := lo*n/workers, hi*n/workers
		input, w, output := (*C.float)(&src[0]), (*C.uint8_t)(&weight[first*stride]), (*C.float)(&dst[first])
		switch {
		case packed && rows == 1:
			C.q5_packed_matvec(input, w, output, C.int(end-first), C.int(blocks), rebased)
		case packed:
			C.q5_packed_matmat(input, interleaved, w, output, C.int(rows), C.int(end-first), C.int(blocks), C.int(n), paired, rebased)
		case rows == 1:
			C.q5_exact_matvec(input, w, output, C.int(end-first), C.int(blocks))
		default:
			C.q5_exact_matmat(input, w, output, C.int(rows), C.int(end-first), C.int(blocks), C.int(n))
		}
	})
}

type q5Layout int

const (
	q5Raw q5Layout = iota
	q5Packed
	q5Rebased
)

func q5RebaseFlag(layout q5Layout) C.int {
	if layout == q5Rebased {
		return 1
	}
	return 0
}

const q5RawBlockBytes = 176
const q5PackedBlockBytes = 336

// exactQ5Weight owns an immutable snapshot in feature order. It retains
// the original block header for reconstructing bytes on the generic path.
type exactQ5Weight struct {
	pool        *workerPool
	cleanup     runtime.Cleanup
	mu          sync.RWMutex
	packed, raw []byte
	rawOnce     sync.Once
	rows, cols  int
	layout      q5Layout
}

func (p provider) uploadExactQ5(raw []byte, rows, cols int) (backend.ResidentWeight, error) {
	if rows <= 0 || cols <= 0 || cols%256 != 0 || rows > math.MaxInt32 || cols > math.MaxInt32 {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection dimensions %d by %d", rows, cols)
	}
	// The larger resident layout pays off on the measured large matrices.
	if rows < 4096 || cols < 2048 {
		return nil, backend.ErrQuantUnsupported
	}
	blocks := cols / 256
	if rows > math.MaxInt/(blocks*q5PackedBlockBytes) || len(raw) != rows*blocks*q5RawBlockBytes {
		return nil, fmt.Errorf("cpu-q8k: invalid Q5_K projection weight size %d", len(raw))
	}
	packed := make([]byte, rows*blocks*q5PackedBlockBytes)
	var allowRebase C.int
	if p.pool != nil && p.pool.groupLimit > 0 {
		allowRebase = 1
	}
	layout := q5Layout(C.q5_exact_pack((*C.uint8_t)(&raw[0]), (*C.uint8_t)(&packed[0]), C.size_t(rows*blocks), allowRebase))
	w := &exactQ5Weight{pool: p.pool, packed: packed, rows: rows, cols: cols, layout: layout}
	if p.pool != nil {
		p.pool.acquire()
		w.cleanup = runtime.AddCleanup(w, (*workerPool).release, p.pool)
	}
	return w, nil
}

func (w *exactQ5Weight) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.pool != nil {
		w.cleanup.Stop()
		w.pool.release()
		w.pool = nil
	}
	w.packed, w.raw = nil, nil
	return nil
}

func (w *exactQ5Weight) original() []byte {
	w.rawOnce.Do(func() {
		blocks := w.rows * (w.cols / 256)
		w.raw = make([]byte, blocks*q5RawBlockBytes)
		C.q5_exact_unpack((*C.uint8_t)(&w.packed[0]), (*C.uint8_t)(&w.raw[0]), C.size_t(blocks), q5RebaseFlag(w.layout))
	})
	return w.raw
}

func (w *exactQ5Weight) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[1] != w.cols {
		return nil, fmt.Errorf("cpu-q8k: input must have %d columns", w.cols)
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return nil, fmt.Errorf("cpu-q8k: weight is closed")
	}
	if x.Shape()[0] != 1 || x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU {
		return gguf.QMatMul(x, w.original(), gguf.Q5_K, w.rows, w.cols)
	}
	out := tensor.New(tensor.F32, tensor.Shape{1, w.rows})
	w.project(x, out)
	return out, nil
}

func (w *exactQ5Weight) QMatMulInto(x, out *tensor.Tensor) error {
	if x == nil || !x.Shape().Equal(tensor.Shape{1, w.cols}) || x.Dtype() != tensor.F32 ||
		x.Device().Kind() != tensor.KindCPU || !validProjectionDestination(out, x, w.rows) {
		return backend.ErrQuantUnsupported
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return fmt.Errorf("cpu-q8k: weight is closed")
	}
	w.project(x, out)
	return nil
}

func (w *exactQ5Weight) QMatMulStrictBatch(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] < 2 || x.Shape()[0] > shortI8MMPrefillRows ||
		x.Shape()[1] != w.cols || x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU {
		return nil, backend.ErrQuantUnsupported
	}
	x = x.Contiguous()
	for _, v := range x.Storage().F32()[x.Offset():][:x.Numel()] {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return nil, backend.ErrQuantUnsupported
		}
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return nil, fmt.Errorf("cpu-q8k: weight is closed")
	}
	out := tensor.New(tensor.F32, tensor.Shape{x.Shape()[0], w.rows})
	w.project(x, out)
	return out, nil
}

func (w *exactQ5Weight) project(x, out *tensor.Tensor) {
	x = x.Contiguous()
	src := x.Storage().F32()[x.Offset():][:x.Numel()]
	weights := w.packed
	if w.layout == q5Raw {
		weights = w.original()
	}
	runExactQ5(w.pool, src, weights, out.Storage().F32(), x.Shape()[0], w.rows, w.cols, w.layout)
}
