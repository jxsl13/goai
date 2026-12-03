//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

/*
#cgo CFLAGS: -O3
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
	fuser backend.SwiGLUInPlaceFuser
}

func (provider) Name() backend.Name                                     { return backend.CPUQ8K }
func (provider) Device() tensor.Device                                  { return tensor.CPU() }
func (provider) Synchronize() error                                     { return nil }
func (provider) Kernel(backend.Op, tensor.Dtype) (backend.Kernel, bool) { return nil, false }
func (p provider) FuseSwiGLUInPlace(gate, up *tensor.Tensor) bool {
	return p.fuser != nil && p.fuser.FuseSwiGLUInPlace(gate, up)
}

func init() {
	if C.q8k_available() == 0 {
		return
	}
	cpu, _ := backend.Get(backend.CPU)
	fuser, _ := cpu.(backend.SwiGLUInPlaceFuser)
	backend.Register(provider{fuser: fuser})
}

// A resident weight owns a lossless packed snapshot. The ordinary CPU path
// reconstructs the original GGUF layout on first use.
type weight struct {
	mu                    sync.RWMutex
	raw, packed           []byte
	rawOnce               sync.Once
	rawBytes              int
	rows, cols, tileBytes int
	qt                    gguf.QuantType
	six                   C.int
}

func (provider) UploadQuant(raw []byte, code uint32, rows, cols int) (backend.ResidentWeight, error) {
	qt := gguf.QuantType(code)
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
	return &weight{rawBytes: len(raw), packed: packed, rows: rows, cols: cols, qt: qt, six: six, tileBytes: tileBytes}, nil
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
	w.packed = nil
	w.raw = nil
	return nil
}

// quantize uses the first signed peak of each 256-value block, as in GGML's
// Q8_K reference quantizer. Finite inputs whose scale overflows take the
// ordinary floating-point path.
func quantize(x []float32) ([]C.q8k_activation, bool) {
	blocks := make([]C.q8k_activation, len(x)/256)
	for b := range blocks {
		group := x[b*256:][:256]
		var magnitude, peak float32
		for _, v := range group {
			if math.IsNaN(float64(v)) {
				return nil, false
			}
			if a := float32(math.Abs(float64(v))); a > magnitude {
				magnitude, peak = a, v
			}
		}
		if magnitude == 0 {
			continue
		}
		multiplier := float32(-127) / peak
		if multiplier == 0 || math.IsInf(float64(multiplier), 0) {
			return nil, false
		}
		blocks[b].scale = C.float(1 / multiplier)
		for i, v := range group {
			q := C.int8_t(min(127, math.RoundToEven(float64(v*multiplier))))
			blocks[b].qs[i] = q
			blocks[b].sums[i/32] += C.int16_t(q)
		}
	}
	return blocks, true
}

func (w *weight) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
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
	if x.Shape()[0] != 1 || x.Dtype() != tensor.F32 {
		return gguf.QMatMul(x, w.original(), w.qt, w.rows, w.cols)
	}
	x = x.Contiguous()
	q, ok := quantize(x.Storage().F32()[x.Offset():][:w.cols])
	if !ok {
		return gguf.QMatMul(x, w.original(), w.qt, w.rows, w.cols)
	}
	out := tensor.New(tensor.F32, tensor.Shape{1, w.rows})
	dst := out.Storage().F32()
	tiles := w.rows / 4
	// One four-row tile covers 1,024 products per activation block.
	workBlocks := tiles * len(q)
	workers := min(tiles, runtime.GOMAXPROCS(0), max(1, workBlocks/32))
	parallel.Rows(workers, func(lo, hi int) {
		start, end := lo*tiles/workers, hi*tiles/workers
		C.q8k_matvec(w.six, (*C.uint8_t)(&w.packed[start*w.tileBytes]), &q[0], (*C.float)(&dst[4*start]), C.int(end-start), C.int(len(q)))
	})
	return out, nil
}
