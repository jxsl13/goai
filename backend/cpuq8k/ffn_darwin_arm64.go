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
	return C.q8k_swiglu((*C.float)(&g[0]), (*C.float)(&u[0]), C.int(n)) != 0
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
	width := min(limit, p.pool.groupLimit)
	if width < 2 {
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
	hiddenBlocks := gate.rows / 256
	if gate.cols != x.Shape()[1] || up.cols != gate.cols || up.rows != gate.rows ||
		down.cols != gate.rows || gate.rows%256 != 0 || hiddenBlocks < width {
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
