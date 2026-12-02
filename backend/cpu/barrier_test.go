package cpu

import (
	"sync"
	"testing"
)

// A barrier must stay with its caller until every worker has finished its
// last update. Concurrent calls immediately reuse the bounded barrier cache.
func TestParallelWorkBarrierReuse(t *testing.T) {
	var callers sync.WaitGroup
	for range 12 {
		callers.Go(func() {
			for range 32 {
				var visits [64]int
				parallelWork(len(visits), 1<<15, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						visits[i]++
					}
				})
				for i, count := range visits {
					if count != 1 {
						t.Errorf("index %d visited %d times", i, count)
						return
					}
				}
			}
		})
	}
	callers.Wait()
}
