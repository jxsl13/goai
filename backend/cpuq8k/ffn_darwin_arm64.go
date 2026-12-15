//go:build cgo && !goexperiment.simd

package cpuq8k

/*
#cgo CFLAGS: -DGOAI_Q8K_FFN
#include "kernels.h"
*/
import "C"

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/cpuactivation"
	"github.com/jxsl13/goai/tensor"
)

// FuseSwiGLUStrictBatch uses the same activation as the native one-row FFN.
// The inputs are private projections, and a rejected block is discarded.
func (groupedProvider) FuseSwiGLUStrictBatch(gate, up *tensor.Tensor) bool {
	if gate == nil || up == nil || gate.Dtype() != tensor.F32 || up.Dtype() != tensor.F32 ||
		!gate.Shape().Equal(up.Shape()) || !gate.IsContiguous() || !up.IsContiguous() ||
		gate.Storage() == up.Storage() {
		return false
	}
	n := gate.Numel()
	if n == 0 || n%4 != 0 || n > math.MaxInt32 {
		return false
	}
	g := gate.Storage().F32()[gate.Offset():]
	u := up.Storage().F32()[up.Offset():]
	return cpuactivation.FuseSwiGLU(g[:n], u[:n])
}

// QMatMulResidentSwiGLUInto runs the three projections for one eager CPU row.
// The destinations belong to the caller's scratch workspace. A false return
// leaves the inputs intact and the destinations ready to be overwritten.
func (p groupedProvider) QMatMulResidentSwiGLUInto(x *tensor.Tensor, handles [3]backend.ResidentWeight, out [3]*tensor.Tensor) bool {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 || x.Dtype() != tensor.F32 ||
		x.Device().Kind() != tensor.KindCPU || p.pool == nil {
		return false
	}
	limit := min(runtime.GOMAXPROCS(0), p.pool.limit)
	if limit < 2 || p.pool.groupLimit < 2 {
		return false
	}
	var weights [3]*weight
	for i, handle := range handles {
		w, ok := handle.(*weight)
		if !ok || w == nil || !validProjectionDestination(out[i], x, w.rows) {
			return false
		}
		for j := range i {
			if weights[j] == w || out[j].Storage() == out[i].Storage() {
				return false
			}
		}
		if !w.mu.TryRLock() {
			return false
		}
		defer w.mu.RUnlock()
		if w.packed == nil || w.pool != p.pool {
			return false
		}
		weights[i] = w
	}
	gate, up, down := weights[0], weights[1], weights[2]
	packedBytes := uint64(len(gate.packed)) + uint64(len(up.packed)) + uint64(len(down.packed))
	hiddenBlocks := gate.rows / 256
	// A worker needs at least one hidden block. A wider team must not
	// disqualify a narrow layer that could run on one cluster.
	width := p.pool.decodeWidth(min(limit, hiddenBlocks), packedBytes)
	if gate.cols != x.Shape()[1] || up.cols != gate.cols || up.rows != gate.rows ||
		down.cols != gate.rows || gate.rows%256 != 0 || hiddenBlocks < min(limit, p.pool.groupLimit) {
		return false
	}

	row := activations.Get().(*activationRow)
	defer activations.Put(row)
	input := x.Contiguous()
	if !row.quantize(input.Storage().F32()[input.Offset():][:gate.cols]) {
		return false
	}
	hidden := activations.Get().(*activationRow)
	defer activations.Put(hidden)
	if cap(*hidden) < hiddenBlocks {
		*hidden = make(activationRow, hiddenBlocks)
	} else {
		*hidden = (*hidden)[:hiddenBlocks]
	}
	eligible := p.pool.enter(limit)
	defer p.pool.leave()
	if !eligible {
		return false
	}
	team := p.pool.readLockTeam(limit)
	defer p.pool.mu.RUnlock()
	if team == nil {
		return false
	}

	return C.q8k_team_run_ffn(team, &(*row)[0], &(*hidden)[0], C.int(len(*row)), C.int(hiddenBlocks), C.int(width),
		gate.six, (*C.uint8_t)(&gate.packed[0]), (*C.float)(&out[0].Storage().F32()[0]), C.int(gate.rows/4),
		up.six, (*C.uint8_t)(&up.packed[0]), (*C.float)(&out[1].Storage().F32()[0]), C.int(up.rows/4),
		down.six, (*C.uint8_t)(&down.packed[0]), (*C.float)(&out[2].Storage().F32()[0]), C.int(down.rows/4)) != 0
}

// QMatMulSwiGLUStrictBatch executes an exact verifier or short prefill FFN in
// one team job. Rejected quantization returns no usable output.
func (p groupedProvider) QMatMulSwiGLUStrictBatch(x *tensor.Tensor, handles [3]backend.ResidentWeight) (*tensor.Tensor, bool, error) {
	if !i8mmBatchAvailable || x == nil || x.Ndim() != 2 ||
		x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU || p.pool == nil {
		return nil, false, nil
	}
	rows := x.Shape()[0]
	if rows < 2 || rows > shortI8MMPrefillRows {
		return nil, false, nil
	}
	limit := min(runtime.GOMAXPROCS(0), p.pool.limit)
	// Use a partial second cluster once at least six workers are available.
	// Keep the full-width path on hosts with a larger single cluster.
	minWorkers := min(8, max(6, p.pool.groupLimit+1))
	if limit < minWorkers {
		return nil, false, nil
	}
	var weights [3]*weight
	for i, handle := range handles {
		w, ok := handle.(*weight)
		if !ok || w == nil {
			return nil, false, nil
		}
		for j := range i {
			if weights[j] == w {
				return nil, false, nil
			}
		}
		if !w.mu.TryRLock() {
			return nil, false, nil
		}
		defer w.mu.RUnlock()
		if w.packed == nil || w.pool != p.pool {
			return nil, false, nil
		}
		weights[i] = w
	}
	gate, up, down := weights[0], weights[1], weights[2]
	hiddenBlocks := gate.rows / 256
	if gate.cols != x.Shape()[1] || up.cols != gate.cols || up.rows != gate.rows ||
		down.cols != gate.rows || gate.rows%256 != 0 || hiddenBlocks < limit {
		return nil, false, nil
	}
	eligible := p.pool.enter(limit)
	defer p.pool.leave()
	if !eligible {
		return nil, false, nil
	}
	team := p.pool.readLockTeam(limit)
	defer p.pool.mu.RUnlock()
	if team == nil {
		return nil, false, nil
	}

	input, ok := prepareI8MMActivation(x)
	if !ok {
		return nil, true, backend.ErrQuantUnsupported
	}
	defer input.release()
	hidden := activations.Get().(*activationRow)
	defer activations.Put(hidden)
	if cap(*hidden) < rows*hiddenBlocks {
		*hidden = make(activationRow, rows*hiddenBlocks)
	} else {
		*hidden = (*hidden)[:rows*hiddenBlocks]
	}
	// i8mm consumes packed pairs and reads a remaining odd row directly.
	size := (rows &^ 1) * gate.rows
	var packed []int8
	if size <= 1<<20 {
		buf := i8mmInputPool.Get().(*[]int8)
		defer i8mmInputPool.Put(buf)
		if cap(*buf) < size {
			*buf = make([]int8, size)
		}
		packed = (*buf)[:size]
	} else {
		packed = make([]int8, size)
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, down.rows})
	ok = C.q8k_team_run_ffn_batch(team, &(*input.activation)[0], (*C.int8_t)(&input.packed[0]),
		&(*hidden)[0], (*C.int8_t)(&packed[0]), C.int(gate.cols/256), C.int(hiddenBlocks), C.int(rows), C.int(limit),
		gate.six, (*C.uint8_t)(&gate.packed[0]), C.int(gate.rows/4),
		up.six, (*C.uint8_t)(&up.packed[0]), C.int(up.rows/4),
		down.six, (*C.uint8_t)(&down.packed[0]), (*C.float)(&out.Storage().F32()[0]), C.int(down.rows/4)) != 0
	if !ok {
		return nil, true, backend.ErrQuantUnsupported
	}
	return out, true, nil
}
