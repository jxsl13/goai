//go:build cgo && (darwin || linux)

package cpuq8k

/*
#cgo CFLAGS: -DGOAI_Q8K_I8MM
#include "kernels.h"
int q8k_has_i8mm(void);
void q8k_team_run_i8mm(q8k_team *t, int q6, const uint8_t *weights,
  const q8k_activation *x, const int8_t *packed_input, float *dst,
  int tiles, int blocks, int rows, int limit);
void q8k_pack_i8mm_input(int8_t *packed, const q8k_activation *x, int blocks, int rows);
void q8k_matmat_i8mm(int q6, const uint8_t *weights, const q8k_activation *x,
                 const int8_t *packed, float *dst, int tiles, int blocks, int rows, int stride);
*/
import "C"

import (
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var i8mmBatchAvailable = C.q8k_has_i8mm() != 0

const maxI8MMRows = 512

func supportsI8MMPrefillRows(rows int) bool {
	minRows := 16
	if runtime.GOOS == "darwin" {
		minRows = 2
	}
	return i8mmBatchAvailable && rows >= minRows && rows <= maxI8MMRows
}

var i8mmInputPool = sync.Pool{New: func() any { return new([]int8) }}

func (w *weight) tryI8MMBatch(x *tensor.Tensor) *tensor.Tensor {
	rows := x.Shape()[0]
	if !supportsI8MMPrefillRows(min(rows, maxI8MMRows)) {
		return nil
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, w.rows})
	dst := out.Storage().F32()
	chunks := 1 + (rows-1)/maxI8MMRows
	per, extra := rows/chunks, rows%chunks
	for i := range chunks {
		start := i*per + min(i, extra)
		end := (i+1)*per + min(i+1, extra)
		tile := x
		if chunks > 1 {
			tile, _ = x.Slice(0, start, end)
		}
		if !w.projectI8MM(tile, dst[start*w.rows:end*w.rows]) {
			return nil
		}
	}
	return out
}

func (w *weight) projectI8MM(x *tensor.Tensor, dst []float32) bool {
	input, ok := prepareI8MMActivation(x)
	if !ok {
		return false
	}
	defer input.release()
	act, packed := *input.activation, input.packed
	rows := x.Shape()[0]
	blocks := w.cols / 256
	tiles := w.rows / 4
	workers := min(tiles, runtime.GOMAXPROCS(0), parallel.Workers())
	// The native team amortizes wakeups across Apple prefill projections.
	if runtime.GOOS == "darwin" && rows <= groupedI8MMPrefillRows && w.pool != nil &&
		w.pool.runI8MM(w, act, packed, dst, tiles, blocks, rows, workers) {
		return true
	}
	parallel.Rows(workers, func(lo, hi int) {
		begin, end := lo*tiles/workers, hi*tiles/workers
		C.q8k_matmat_i8mm(w.six, (*C.uint8_t)(&w.packed[begin*w.tileBytes]), &act[0],
			(*C.int8_t)(&packed[0]), (*C.float)(&dst[begin*4]), C.int(end-begin), C.int(blocks), C.int(rows), C.int(w.rows))
	})
	return true
}

type i8mmActivation struct {
	activation *activationRow
	packed     []int8
	scratch    *[]int8
}

func prepareI8MMActivation(x *tensor.Tensor) (i8mmActivation, bool) {
	if !x.IsContiguous() {
		x = x.Contiguous()
	}
	data := x.Storage().F32()[x.Offset():]
	rows, cols := x.Shape()[0], x.Shape()[1]
	blocks := cols / 256
	holder := activations.Get().(*activationRow)
	if cap(*holder) < rows*blocks {
		*holder = make(activationRow, rows*blocks)
	}
	act := (*holder)[:rows*blocks]
	*holder = act
	for row := range rows {
		if C.q8k_quantize((*C.float)(&data[row*cols]), &act[row*blocks], C.int(blocks)) == 0 {
			activations.Put(holder)
			return i8mmActivation{}, false
		}
	}
	var input i8mmActivation
	input.activation = holder
	size := (rows &^ 1) * cols
	if size <= 1<<20 {
		input.scratch = i8mmInputPool.Get().(*[]int8)
		if cap(*input.scratch) < size {
			*input.scratch = make([]int8, size)
		}
		input.packed = (*input.scratch)[:size]
	} else {
		input.packed = make([]int8, size)
	}
	C.q8k_pack_i8mm_input((*C.int8_t)(&input.packed[0]), &act[0], C.int(blocks), C.int(rows))
	return input, true
}

func (input i8mmActivation) release() {
	activations.Put(input.activation)
	if input.scratch != nil {
		i8mmInputPool.Put(input.scratch)
	}
}

func (p *workerPool) runI8MM(w *weight, act activationRow, packed []int8, dst []float32, tiles, blocks, rows, workers int) bool {
	limit := min(runtime.GOMAXPROCS(0), p.limit)
	if limit < 2 {
		return false
	}
	eligible := p.enter(limit)
	defer p.leave()
	if !eligible {
		return false
	}
	team := p.readLockTeam(limit)
	defer p.mu.RUnlock()
	if team == nil {
		return false
	}
	C.q8k_team_run_i8mm(team, w.six, (*C.uint8_t)(&w.packed[0]), &act[0],
		(*C.int8_t)(&packed[0]), (*C.float)(&dst[0]), C.int(tiles), C.int(blocks),
		C.int(rows), C.int(min(workers, limit)))
	return true
}

// strictBatchOutput accepts only a complete, independent CPU destination.
func strictBatchOutput(x, reuse *tensor.Tensor, width int) *tensor.Tensor {
	shape := tensor.Shape{x.Shape()[0], width}
	if reuse != nil && reuse.Shape().Equal(shape) && reuse.Dtype() == tensor.F32 &&
		reuse.Device().Kind() == tensor.KindCPU && reuse.Offset() == 0 &&
		reuse.IsContiguous() && reuse.Storage() != x.Storage() {
		return reuse
	}
	return tensor.New(tensor.F32, shape)
}

// QMatMulStrictBatch uses only the native K-quant kernel. A batch that
// cannot be quantized must not change the arithmetic for its other rows.
func (w *weight) QMatMulStrictBatch(x, reuse *tensor.Tensor) (*tensor.Tensor, error) {
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil || x == nil || x.Ndim() != 2 || x.Shape()[1] != w.cols ||
		x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU ||
		x.Shape()[0] < 2 || x.Shape()[0] > shortI8MMPrefillRows {
		return nil, backend.ErrQuantUnsupported
	}
	if !supportsI8MMPrefillRows(x.Shape()[0]) {
		return nil, backend.ErrQuantUnsupported
	}
	out := strictBatchOutput(x, reuse, w.rows)
	if w.projectI8MM(x, out.Storage().F32()) {
		return out, nil
	}
	return nil, backend.ErrQuantUnsupported
}
