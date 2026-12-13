//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

/*
#cgo CFLAGS: -O3
#cgo linux CFLAGS: -pthread
#cgo linux LDFLAGS: -pthread
#cgo arm64 CFLAGS: -march=armv8.2-a+dotprod+fp16
#include "kernels.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

type provider struct {
	cpu   backend.Backend
	mha   backend.Kernel
	fuser backend.SwiGLUInPlaceFuser
	pool  *workerPool
}

func (provider) Name() backend.Name    { return backend.CPUQ8K }
func (provider) Device() tensor.Device { return tensor.CPU() }
func (provider) Synchronize() error    { return nil }
func (p provider) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	if dt != tensor.F32 {
		return nil, false
	}
	if op == backend.OpMHA && p.mha != nil {
		return p.attention, true
	}
	return p.cpu.Kernel(op, dt)
}

func (p provider) IntoKernel(op backend.Op, dt tensor.Dtype) (backend.IntoKernel, bool) {
	if dt == tensor.F32 && (op == backend.OpAdd || op == backend.OpRMSNorm || op == backend.OpRoPE) {
		if into, ok := p.cpu.(backend.IntoBackend); ok {
			return into.IntoKernel(op, dt)
		}
	}
	return nil, false
}

func (p provider) FuseSwiGLUInPlace(gate, up *tensor.Tensor) bool {
	return p.fuser != nil && p.fuser.FuseSwiGLUInPlace(gate, up)
}

func init() {
	if C.q8k_available() == 0 {
		return
	}
	cpu, _ := backend.Get(backend.CPU)
	fuser, _ := cpu.(backend.SwiGLUInPlaceFuser)
	mha, _ := cpu.Kernel(backend.OpMHA, tensor.F32)
	limit := runtime.NumCPU()
	if cores := int(C.q8k_core_limit()); cores > 0 {
		limit = min(limit, cores)
	}
	var groupCacheBytes C.uint32_t
	groupLimit := int(C.q8k_group_limit(&groupCacheBytes))
	p := &provider{cpu: cpu, mha: mha, fuser: fuser, pool: &workerPool{
		limit: limit, groupLimit: groupLimit, groupCacheBytes: uint64(groupCacheBytes),
	}}
	// The shared submission improves the M2 Pro cluster-sized worker
	// group. Other hosts retain the established per-projection scheduling.
	if p.pool.groupLimit > 0 {
		backend.Register(&groupedProvider{p})
	} else {
		backend.Register(p)
	}
}

// A resident weight owns a lossless packed snapshot. The ordinary CPU path
// reconstructs the original GGUF layout on first use.
type weight struct {
	pool                  *workerPool
	cleanup               runtime.Cleanup
	mu                    sync.RWMutex
	raw, packed           []byte
	rawOnce               sync.Once
	rawBytes              int
	rows, cols, tileBytes int
	qt                    gguf.QuantType
	six                   C.int
}

// SupportsHostExpertRow reports whether this projection owns a matching
// host-resident weight and returns independent F32 outputs on this backend.
func (w *weight) SupportsHostExpertRow(b backend.Backend, rows, cols int) bool {
	if w == nil || w.rows != rows || w.cols != cols {
		return false
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.pool == nil {
		return false
	}
	switch p := b.(type) {
	case *provider:
		return w.pool == p.pool
	case *groupedProvider:
		return w.pool == p.pool
	default:
		return false
	}
}

func (p provider) UploadQuant(raw []byte, code uint32, rows, cols int) (backend.ResidentWeight, error) {
	qt := gguf.QuantType(code)
	if qt == gguf.Q5_K {
		return p.uploadExactQ5(raw, rows, cols)
	}
	if qt != gguf.Q4_K && qt != gguf.Q6_K {
		return nil, backend.ErrQuantUnsupported
	}
	if rows <= 0 || cols <= 0 || rows > math.MaxInt32 || cols > math.MaxInt32 || cols%256 != 0 {
		return nil, fmt.Errorf("cpu-q8k: invalid weight dimensions %d by %d", rows, cols)
	}
	if rows%4 != 0 {
		return nil, backend.ErrQuantUnsupported
	}
	blocks := cols / 256
	var six C.int
	blockBytes := 144
	if qt == gguf.Q6_K {
		six, blockBytes = 1, 210
	}
	if rows > math.MaxInt/(blocks*blockBytes) || len(raw) != rows*blocks*blockBytes {
		return nil, fmt.Errorf("cpu-q8k: weight length %d does not match %d by %d", len(raw), rows, cols)
	}
	tileBytes := blocks * int(C.q8k_tile_bytes(six))
	if rows/4 > math.MaxInt/tileBytes {
		return nil, errors.New("cpu-q8k: packed weight too large")
	}
	packed := make([]byte, rows/4*tileBytes)
	C.q8k_pack(six, (*C.uint8_t)(&raw[0]), (*C.uint8_t)(&packed[0]), C.int(rows), C.int(blocks))
	w := &weight{pool: p.pool, rawBytes: len(raw), packed: packed, rows: rows, cols: cols, qt: qt, six: six, tileBytes: tileBytes}
	if p.pool != nil {
		p.pool.acquire()
		w.cleanup = runtime.AddCleanup(w, (*workerPool).release, p.pool)
	}
	return w, nil
}

// original is called while holding mu for reading.
func (w *weight) original() []byte {
	w.rawOnce.Do(func() {
		w.raw = make([]byte, w.rawBytes)
		C.q8k_unpack(w.six, (*C.uint8_t)(&w.packed[0]), (*C.uint8_t)(&w.raw[0]), C.int(w.rows), C.int(w.cols/256))
	})
	return w.raw
}

func (w *weight) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.pool != nil {
		w.cleanup.Stop()
		w.pool.release()
		w.pool = nil
	}
	w.packed = nil
	w.raw = nil
	return nil
}

// Each projection owns its scratch until its last native worker returns.
type activationRow []C.q8k_activation

var activations = sync.Pool{New: func() any { return new(activationRow) }}

func (r *activationRow) quantize(x []float32) bool {
	n := len(x) / 256
	if cap(*r) < n {
		*r = make(activationRow, n)
	} else {
		*r = (*r)[:n]
	}
	return n == 0 || C.q8k_quantize((*C.float)(&x[0]), &(*r)[0], C.int(n)) != 0
}

const shortI8MMPrefillRows = 32

func (w *weight) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	return w.qMatMul(x, nil)
}

func (w *weight) QMatMulInto(x, out *tensor.Tensor) error {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 || x.Dtype() != tensor.F32 ||
		x.Device().Kind() != tensor.KindCPU || !validProjectionDestination(out, x, w.rows) {
		return backend.ErrQuantUnsupported
	}
	_, err := w.qMatMul(x, out)
	return err
}

func validProjectionDestination(out, x *tensor.Tensor, width int) bool {
	return out != nil && out.Dtype() == tensor.F32 && out.Device().Kind() == tensor.KindCPU &&
		out.Ndim() == 2 && out.Shape()[0] == 1 && out.Shape()[1] == width &&
		out.IsContiguous() && out.Offset() == 0 && out.Storage() != x.Storage()
}

func (w *weight) qMatMul(x, out *tensor.Tensor) (*tensor.Tensor, error) {
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return nil, errors.New("cpu-q8k: weight is closed")
	}
	if x == nil || x.Ndim() != 2 || x.Shape()[1] != w.cols {
		return nil, fmt.Errorf("cpu-q8k: input must have %d columns", w.cols)
	}
	if x.Shape()[0] == 0 {
		return tensor.New(tensor.F32, tensor.Shape{0, w.rows}), nil
	}
	if x.Shape()[0] > 1 && x.Dtype() == tensor.F32 {
		if batch := w.tryIntelBatch(x); batch != nil {
			return batch, nil
		}
		// I8MM wins for a single AMX-sized prompt tile on M2.
		if amxHalfPrefillEligible(x.Shape()[0], w.rows, w.cols) {
			return gguf.QMatMulF32(x, w.original(), w.qt, w.rows, w.cols)
		}
		if batch := w.tryI8MMBatch(x); batch != nil {
			return batch, nil
		}
	}
	if x.Shape()[0] != 1 || x.Dtype() != tensor.F32 {
		return gguf.QMatMul(x, w.original(), w.qt, w.rows, w.cols)
	}
	limit := runtime.GOMAXPROCS(0)
	useGroup := false
	if w.pool != nil {
		limit = min(limit, w.pool.limit)
		if limit > 1 {
			useGroup = w.pool.enter(limit)
			defer w.pool.leave()
		}
	}
	x = x.Contiguous()
	row := activations.Get().(*activationRow)
	defer activations.Put(row)
	if !row.quantize(x.Storage().F32()[x.Offset():][:w.cols]) {
		if out != nil {
			return nil, backend.ErrQuantUnsupported
		}
		return gguf.QMatMul(x, w.original(), w.qt, w.rows, w.cols)
	}
	q := *row
	if out == nil {
		out = tensor.New(tensor.F32, tensor.Shape{1, w.rows})
	}
	dst := out.Storage().F32()
	tiles := w.rows / 4
	// One four-row tile covers 1,024 products per activation block.
	workBlocks := tiles * len(q)
	width := limit
	// A projection at least as large as the cluster's L2 can use the
	// memory bandwidth of both performance clusters.
	if useGroup && w.pool.groupLimit > 0 &&
		(w.pool.groupCacheBytes == 0 || uint64(len(w.packed)) < w.pool.groupCacheBytes) {
		width = min(width, w.pool.groupLimit)
	}
	workers := min(tiles, width, max(1, workBlocks/32))
	if useGroup && workers >= 2 && workers == width && w.pool.run(w, q, dst, tiles, limit, width) {
		return out, nil
	}
	parallel.Rows(workers, func(lo, hi int) { w.matvec(q, dst, lo*tiles/workers, hi*tiles/workers) })
	return out, nil
}

func (w *weight) matvec(q []C.q8k_activation, dst []float32, lo, hi int) {
	C.q8k_matvec(w.six, (*C.uint8_t)(&w.packed[lo*w.tileBytes]), &q[0], (*C.float)(&dst[4*lo]), C.int(hi-lo), C.int(len(q)))
}
