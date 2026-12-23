//go:build cgo && (arm64 || amd64) && (darwin || linux)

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
	groupCacheBytes                uint64
	team                           *C.q8k_team
}

// decodeWidth sizes a single decode submission by the total packed
// weights it streams. Use both M2 Pro performance clusters at a quarter
// of one cluster's L2 capacity (4 MiB).
func (p *workerPool) decodeWidth(limit int, packedBytes uint64) int {
	if p.groupLimit == 0 || p.groupCacheBytes > 0 && packedBytes >= p.groupCacheBytes/4 {
		return limit
	}
	return min(limit, p.groupLimit)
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
		p.team = C.q8k_team_new(C.int(width), C.int(p.groupLimit))
		p.width = width
	}
}

// readLockTeam returns the current team with mu read-locked.
func (p *workerPool) readLockTeam(limit int) *C.q8k_team {
	p.mu.RLock()
	if p.width != limit {
		p.mu.RUnlock()
		p.resize(limit)
		p.mu.RLock()
	}
	return p.team
}

func (p *workerPool) run(w *weight, q []C.q8k_activation, dst []float32, tiles, limit, width int) bool {
	team := p.readLockTeam(limit)
	defer p.mu.RUnlock()
	if team == nil {
		return false
	}
	C.q8k_team_run(team, w.six, (*C.uint8_t)(&w.packed[0]), &q[0], (*C.float)(&dst[0]), C.int(tiles), C.int(len(q)), C.int(width))
	return true
}

func (p *workerPool) runGroup(w [3]*weight, q []C.q8k_activation, dst [3][]float32, limit, width int) bool {
	team := p.readLockTeam(limit)
	defer p.mu.RUnlock()
	if team == nil {
		return false
	}
	var six [3]C.int
	var packed [3]*C.uint8_t
	var output [3]*C.float
	var tiles [3]C.int
	for i, projection := range w {
		if projection != nil {
			six[i] = projection.six
			packed[i] = (*C.uint8_t)(&projection.packed[0])
			output[i] = (*C.float)(&dst[i][0])
			tiles[i] = C.int(projection.rows / 4)
		}
	}
	C.q8k_team_run_group(team, &q[0], C.int(len(q)), C.int(width),
		six[0], packed[0], output[0], tiles[0],
		six[1], packed[1], output[1], tiles[1],
		six[2], packed[2], output[2], tiles[2])
	return true
}
