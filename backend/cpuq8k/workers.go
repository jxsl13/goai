//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

// #include "kernels.h"
import "C"

import (
	"slices"
	"sync"
)

// A pool belongs to the provider and is shared by its resident handles.
type workerPool struct {
	mu                      sync.Mutex
	limit, groupLimit, refs int
	groups                  []*workerGroup
	failedWidth             int
}

type workerGroup struct {
	team  *C.q8k_team
	width int
	busy  bool
}

func (p *workerPool) acquire() {
	p.mu.Lock()
	p.refs++
	p.mu.Unlock()
}

func (p *workerPool) release() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.refs--
	if p.refs == 0 {
		for _, g := range p.groups {
			C.q8k_team_free(g.team)
		}
		p.groups = nil
		p.failedWidth = 0
	}
}

// borrow retains only groups appropriate for the current thread limit.
// A busy group finishes its in-flight call before it can be retired.
func (p *workerPool) borrow(limit, width int) *workerGroup {
	p.mu.Lock()
	defer p.mu.Unlock()
	maxGroups := limit / width
	count := len(p.groups)
	p.groups = slices.DeleteFunc(p.groups, func(g *workerGroup) bool {
		if !g.busy && (g.width != width || count > maxGroups) {
			C.q8k_team_free(g.team)
			count--
			return true
		}
		return false
	})
	for _, g := range p.groups {
		if !g.busy && g.width == width {
			g.busy = true
			return g
		}
	}
	// Count helpers in differently sized in-flight groups as well. Limit
	// total standing native helpers when GOMAXPROCS changes concurrently.
	used := 0
	for _, g := range p.groups {
		used += g.width - 1
	}
	if len(p.groups) >= maxGroups || used+width-1 >= limit || width == p.failedWidth {
		return nil
	}
	t := C.q8k_team_new(C.int(width))
	if t == nil {
		p.failedWidth = width
		return nil
	}
	p.failedWidth = 0
	g := &workerGroup{team: t, width: width, busy: true}
	p.groups = append(p.groups, g)
	return g
}

func (p *workerPool) put(g *workerGroup) {
	p.mu.Lock()
	g.busy = false
	p.mu.Unlock()
}
