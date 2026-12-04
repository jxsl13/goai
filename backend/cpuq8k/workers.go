//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

// #include "kernels.h"
import "C"

import "sync"

// A provider shares native helpers across its resident weights. The read
// lock keeps a team alive for the duration of a call. Separate submissions
// can use it concurrently.
type workerPool struct {
	traffic                        sync.Mutex
	active                         int
	overlapped, saturated          bool
	parkDelay                      int // uncontended projections remaining before parking is eligible
	mu                             sync.RWMutex
	limit, groupLimit, refs, width int
	team                           *C.q8k_team
}

// When independent callers already occupy the CPU limit, use the ordinary
// Go row scheduler across the overlap. One completely unshared projection
// ends the busy period, so a lone decoder can resume native dispatch.
func (p *workerPool) enter(limit int) bool {
	p.traffic.Lock()
	defer p.traffic.Unlock()
	p.active++
	p.overlapped = p.active > 1
	// During overlapping requests a gap between products can be shorter
	// than a worker wakeup. Allow two unshared products per available CPU
	// before parking helpers for host attention again.
	if p.overlapped {
		p.parkDelay = 2 * limit
	} else if p.parkDelay > 0 {
		p.parkDelay--
	}
	if p.active >= limit {
		p.saturated = true
	}
	return !p.saturated
}

func (p *workerPool) leave() {
	p.traffic.Lock()
	p.active--
	if p.active == 0 && !p.overlapped {
		p.saturated = false
	}
	p.traffic.Unlock()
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
		C.q8k_team_free(p.team)
		p.team = nil
		p.width = 0
		p.traffic.Lock()
		p.saturated = false
		p.parkDelay = 0
		p.traffic.Unlock()
	}
}

// parkIdle releases polling helpers for a long parallel CPU operation.
// A concurrent projection, or an interval of saturated request traffic,
// retains its normal wake-up policy.
func (p *workerPool) parkIdle() {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.team == nil {
		return
	}
	p.traffic.Lock()
	if p.active == 0 && !p.saturated && p.parkDelay == 0 {
		C.q8k_team_park_idle(p.team)
	}
	p.traffic.Unlock()
}

func (p *workerPool) resize(width int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.width != width {
		C.q8k_team_free(p.team)
		p.team = C.q8k_team_new(C.int(width))
		p.width = width
	}
}

func (p *workerPool) run(w *weight, q []C.q8k_activation, dst []float32, tiles, limit, width int) bool {
	p.mu.RLock()
	if p.width != limit {
		p.mu.RUnlock()
		p.resize(limit)
		p.mu.RLock()
	}
	defer p.mu.RUnlock()
	if p.team == nil {
		return false
	}
	C.q8k_team_run(p.team, w.six, (*C.uint8_t)(&w.packed[0]), &q[0], (*C.float)(&dst[0]), C.int(tiles), C.int(len(q)), C.int(width))
	return true
}
