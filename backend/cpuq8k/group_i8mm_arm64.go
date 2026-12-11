//go:build cgo && (darwin || linux)

package cpuq8k

/*
#include "kernels.h"
void q8k_team_run_group_i8mm(q8k_team *t, const q8k_activation *x, const int8_t *input,
  int blocks, int rows, int limit,
  int q0, const uint8_t *w0, float *d0, int n0,
  int q1, const uint8_t *w1, float *d1, int n1,
  int q2, const uint8_t *w2, float *d2, int n2);
*/
import "C"

import (
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

// SupportsResidentQuantGroupRows reports whether packed projections can share prefill activations.
func (p groupedProvider) SupportsResidentQuantGroupRows(rows int) bool {
	limit := groupedI8MMPrefillRows
	if useAMXHalfPrefill {
		if rows > shortI8MMPrefillRows {
			return rows <= groupedAMXPrefillRows
		}
		limit = shortI8MMPrefillRows
	}
	return runtime.GOOS == "darwin" && rows <= limit && supportsI8MMPrefillRows(rows)
}

const groupedI8MMPrefillRows = 128

// Longer prompts on M2 Pro favor independent AMX projections.
const groupedAMXPrefillRows = 512

func (p groupedProvider) tryI8MMGroup(x *tensor.Tensor, weights [3]*weight, count int) ([3]*tensor.Tensor, bool, error) {
	var out [3]*tensor.Tensor
	limit := min(runtime.GOMAXPROCS(0), p.pool.limit)
	if limit < 2 {
		return out, false, nil
	}
	eligible := p.pool.enter(limit)
	defer p.pool.leave()
	if !eligible {
		return out, false, nil
	}
	team := p.pool.readLockTeam(limit)
	defer p.pool.mu.RUnlock()
	if team == nil {
		return out, false, nil
	}
	rows, cols := x.Shape()[0], weights[0].cols
	input, ok := prepareI8MMActivation(x)
	if !ok {
		return out, false, nil
	}
	defer input.release()
	act, packed := *input.activation, input.packed
	blocks := cols / 256
	var six [3]C.int
	var w [3]*C.uint8_t
	var dst [3]*C.float
	var tiles [3]C.int
	for i, weight := range weights[:count] {
		out[i] = tensor.New(tensor.F32, tensor.Shape{rows, weight.rows})
		six[i] = weight.six
		w[i] = (*C.uint8_t)(&weight.packed[0])
		dst[i] = (*C.float)(&out[i].Storage().F32()[0])
		tiles[i] = C.int(weight.rows / 4)
	}
	C.q8k_team_run_group_i8mm(team, &act[0], (*C.int8_t)(&packed[0]), C.int(blocks), C.int(rows), C.int(limit),
		six[0], w[0], dst[0], tiles[0], six[1], w[1], dst[1], tiles[1], six[2], w[2], dst[2], tiles[2])
	return out, true, nil
}
