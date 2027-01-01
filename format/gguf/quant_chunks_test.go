package gguf

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/jxsl13/goai/internal/parallel"
)

func TestQuantAlignedRanges(t *testing.T) {
	for _, tc := range []struct{ n, work, align int }{
		{17, 256, 1}, {319, 1024, 8}, {1024, 1024, 1}, {3137, 4096, 8}, {4096, 16384, 32}, {47, 131072, 4},
	} {
		visits := make([]atomic.Int32, tc.n)
		qmatmulParallelChunksAligned(tc.n, tc.work, tc.align, func(lo, hi int) {
			if lo < 0 || lo >= hi || hi > tc.n || lo%tc.align != 0 || hi != tc.n && hi%tc.align != 0 {
				t.Errorf("invalid range [%d,%d) for %+v", lo, hi, tc)
				return
			}
			for i := lo; i < hi; i++ {
				visits[i].Add(1)
			}
		})
		for i := range visits {
			if n := visits[i].Load(); n != 1 {
				t.Fatalf("%+v row %d visited %d times", tc, i, n)
			}
		}
	}
}

func TestQuantNestedRanges(t *testing.T) {
	// Expert projections can occupy the same pool as their callers.
	const rows = 1025
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			parallel.Rows(8, func(lo, hi int) {
				for expert := lo; expert < hi; expert++ {
					output := make([]int, rows)
					qmatmulParallelChunksAligned(rows, 4096, 8, func(a, b int) {
						for i := a; i < b; i++ {
							output[i] = expert + i + 1
						}
					})
					for i, v := range output {
						if v != expert+i+1 {
							t.Errorf("expert %d row %d got %d", expert, i, v)
							return
						}
					}
				}
			})
		})
	}
	wg.Wait()
}
