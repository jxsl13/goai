//go:build cgo && (darwin || linux)

package cpuq8k

// #include "kernels.h"
// void q8_exact_project(q8k_team *, const float *, const uint8_t *, float *, int, int, int, int, int);
import "C"

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// q8Project shares each Q8_0 weight across four prompt rows, preserving
// the single-row NEON reduction order. Narrow gates also run during decode.
func (p provider) q8Project(x *tensor.Tensor, weight []byte, n, k int) (*tensor.Tensor, error) {
	rows := x.Shape()[0]
	wide := n > 128
	if p.pool == nil || p.pool.groupLimit == 0 || n < 1 || n > math.MaxInt32 || wide && rows < 4 ||
		k < 32 || k > math.MaxInt32 || k%32 != 0 || x.Shape()[1] != k || len(weight) != n*(k/32)*34 {
		return nil, backend.ErrQuantUnsupported
	}
	// Borrow the resident projection team without creating or resizing it
	// for a gate. A single performance cluster suffices for narrow outputs.
	limit := min(runtime.GOMAXPROCS(0), p.pool.limit)
	width := min(n, limit, p.pool.groupLimit)
	if wide {
		width = min(n, limit)
	}
	var team *C.q8k_team
	if width > 1 {
		use := p.pool.enter(limit)
		defer p.pool.leave()
		if !use {
			return nil, backend.ErrQuantUnsupported
		}
		p.pool.mu.RLock()
		defer p.pool.mu.RUnlock()
		team = p.pool.team
	}
	x = x.Contiguous()
	src := x.Storage().F32()[x.Offset():][:rows*k]
	out := tensor.New(tensor.F32, tensor.Shape{rows, n})
	dst := out.Storage().F32()
	// The first prefill can precede the first resident K-quant projection.
	// Split columns across Go workers until a native team is available.
	if wide && team == nil && width > 1 {
		rowBytes := k / 32 * 34
		parallel.Rows(n, func(lo, hi int) {
			C.q8_exact_project(nil, (*C.float)(&src[0]), (*C.uint8_t)(&weight[lo*rowBytes]), (*C.float)(&dst[lo]),
				C.int(rows), C.int(hi-lo), C.int(k), 1, C.int(n))
		})
	} else {
		C.q8_exact_project(team, (*C.float)(&src[0]), (*C.uint8_t)(&weight[0]), (*C.float)(&dst[0]),
			C.int(rows), C.int(n), C.int(k), C.int(width), C.int(n))
	}
	// Let the GGUF path determine exceptional values and NaN payloads.
	for _, v := range dst {
		if math.Float32bits(v)&0x7f800000 == 0x7f800000 {
			return nil, backend.ErrQuantUnsupported
		}
	}
	return out, nil
}
