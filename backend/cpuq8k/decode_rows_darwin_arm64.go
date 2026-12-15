//go:build cgo && !goexperiment.simd

package cpuq8k

/*
#include "kernels.h"
extern void goai_q8k_decode_rows(uintptr_t, int, int);

static inline int q8k_team_run_decode_rows(q8k_team *team, uintptr_t handle,
                                          int rows, int limit) {
  return q8k_team_run_rows(team, goai_q8k_decode_rows, handle, rows, limit, 0);
}
*/
import "C"

import (
	"runtime"
	"runtime/cgo"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type decodeRows struct {
	run        func(lo, hi int)
	done       sync.WaitGroup
	panicOnce  sync.Once
	panicValue any
}

// RunDecodeRows borrows the projection team for independent head ranges.
// A false result leaves all rows for the caller to compute.
func (p *groupedProvider) RunDecodeRows(n int, wide bool, run func(lo, hi int)) bool {
	limit := min(runtime.GOMAXPROCS(0), p.pool.limit)
	width := min(n, limit)
	if !wide {
		width = min(width, p.pool.groupLimit)
	}
	if width < 2 {
		return false
	}
	eligible := p.pool.enter(limit)
	defer p.pool.leave()
	if !eligible {
		return false
	}
	p.pool.mu.RLock()
	defer p.pool.mu.RUnlock()
	team := p.pool.team
	if team == nil || p.pool.width != limit {
		return false
	}

	work := decodeRows{run: run}
	work.done.Add(width)
	handle := cgo.NewHandle(&work)
	defer handle.Delete()
	used := int(C.q8k_team_run_decode_rows(team, C.uintptr_t(handle), C.int(n), C.int(width)))
	// The native join returns the actual width. Join the callbacks in Go
	// too, so writes to the output rows are visible to the caller.
	work.done.Add(used - width)
	work.done.Wait()
	if work.panicValue != nil {
		panic(work.panicValue)
	}
	return true
}

func (p *groupedProvider) ParkAppendAttention(in []*tensor.Tensor, attrs backend.Attrs) {
	p.parkForAttention(in, attrs)
}

//export goai_q8k_decode_rows
func goai_q8k_decode_rows(handle C.uintptr_t, lo, hi C.int) {
	work := cgo.Handle(handle).Value().(*decodeRows)
	defer work.done.Done()
	defer func() {
		if value := recover(); value != nil {
			work.panicOnce.Do(func() { work.panicValue = value })
		}
	}()
	work.run(int(lo), int(hi))
}
