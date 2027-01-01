package realfft

import (
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/jxsl13/goai/internal/parallel"
)

func checkBands(t *testing.T, workers, n, m int) {
	t.Helper()
	first := make([]int, n)
	second := make([]int, m)
	var failed atomic.Bool
	runBands(workers, fftPass{n, 64, 0, func(lo, hi int) {
		if lo == 0 {
			runtime.Gosched()
		}
		for i := lo; i < hi; i++ {
			first[i]++
		}
	}}, fftPass{m, 64, 0, func(lo, hi int) {
		for _, v := range first {
			if v != 1 {
				failed.Store(true)
			}
		}
		for i := lo; i < hi; i++ {
			second[i]++
		}
	}})
	if failed.Load() {
		t.Error("read before first pass completed")
	}
	for i, v := range second {
		if v != 1 {
			t.Errorf("item %d processed %d times", i, v)
			return
		}
	}
}

func TestFFTBandBarrier(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {5, 33}, {17, 129}, {127, 257}, {720, 161}, {241, 1080}} {
		for _, workers := range []int{1, 2, 5, 8, 12} {
			checkBands(t, workers, size[0], size[1])
		}
	}
}

func TestFFTBandsNested(t *testing.T) {
	// Every available pool worker can itself be running a transform.
	// Nested submissions must tolerate inline execution.
	parallel.Rows(min(12, parallel.Workers()), func(lo, hi int) {
		for range hi - lo {
			checkBands(t, 8, 137, 65)
		}
	})
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() { checkBands(t, 8, 517, 130) })
	}
	wg.Wait()
}

func TestFFTUncachedPass(t *testing.T) {
	// A large column workspace should be requested at most once per
	// pool participant, even when there are many more column groups.
	var calls atomic.Int64
	var rows atomic.Int64
	const n = 513
	first := fftPass{n, 256, maxCachedWorker + 1, func(lo, hi int) {
		calls.Add(1)
		rows.Add(int64(hi - lo))
	}}
	second := fftPass{127, 512, 0, func(lo, hi int) {
		if rows.Load() != n {
			t.Error("early second pass")
		}
	}}
	runPasses(true, first, second)
	if got := calls.Load(); got > int64(parallel.Workers()) {
		t.Fatalf("uncached work split into %d calls for %d workers", got, parallel.Workers())
	}
}
