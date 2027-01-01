package realfft

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

// A pass consists of independent rows or column groups. The second
// pass needs every result of the first, irrespective of transform order.
type fftPass struct {
	count, length int
	scratch       int // requested complex128 values per invocation
	work          func(lo, hi int)
}

func (p fftPass) run() {
	if p.count*p.length >= 4096 {
		parallel.Rows(p.count, p.work)
	} else {
		p.work(0, p.count)
	}
}

func runPasses(par bool, first, second fftPass) {
	if !par {
		first.work(0, first.count)
		second.work(0, second.count)
		return
	}
	size := max(first.count*first.length, second.count*second.length)
	// Short passes spend more time waking workers than computing each
	// additional band. Allow more workers as frame size grows beyond 1M.
	workers := min(runtime.GOMAXPROCS(0), parallel.Workers(), max(8, size>>17))
	// Do not multiply large uncached workspace allocations by the
	// number of dynamic claims. Static passes allocate once per worker.
	if workers < 2 || max(first.scratch, second.scratch) > maxCachedWorker ||
		min(first.count*first.length, second.count*second.length) < 4096 ||
		min(first.count, second.count) < workers {
		first.run()
		second.run()
		return
	}
	runBands(workers, first, second)
}

// Claim bands dynamically within a single pool dispatch. The barrier
// counts processed rows or column groups, not workers. All first-pass
// work has been claimed before anyone waits. If every worker is busy,
// the caller alone can drain both passes without waiting on the pool.
func runBands(workers int, first, second fftPass) {
	var a, b, finished atomic.Int64
	var ready sync.WaitGroup
	width := max(1, first.count/(workers*2))
	step := max(1, second.count/(workers*2))
	ready.Add(1)
	parallel.Rows(workers, func(_, _ int) {
		total := 0
		for {
			lo := int(a.Add(int64(width))) - width
			if lo >= first.count {
				break
			}
			hi := min(first.count, lo+width)
			first.work(lo, hi)
			total += hi - lo
		}
		// Publish once per participant. For closely finishing bands a
		// bounded poll avoids a park and wake between the two axes. A
		// delayed participant sends the others to a blocking wait.
		if total > 0 && finished.Add(int64(total)) == int64(first.count) {
			ready.Done()
		} else {
			for i := 0; i < 32768; i++ {
				if finished.Load() == int64(first.count) {
					break
				}
			}
			if finished.Load() != int64(first.count) {
				ready.Wait()
			}
		}
		for {
			lo := int(b.Add(int64(step))) - step
			if lo >= second.count {
				break
			}
			second.work(lo, min(second.count, lo+step))
		}
	})
}
