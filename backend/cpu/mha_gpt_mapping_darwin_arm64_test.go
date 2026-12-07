//go:build cgo && goexperiment.simd

package cpu

import (
	"syscall"
	"testing"
	"testing/synctest"
	"time"
)

func TestGPTAttentionMappingPoolReuseAndExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		page := syscall.Getpagesize()
		pool := attentionMappingPool{limit: page, ttl: time.Second}
		mapPage := func() []byte {
			t.Helper()
			rows, err := syscall.Mmap(-1, 0, page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = syscall.Munmap(rows) })
			return rows
		}
		mapped, excess := mapPage(), mapPage()
		pool.put(mapped)
		pool.put(excess)
		if err := syscall.Munmap(excess); err == nil {
			t.Fatal("mapping above the idle limit was still mapped")
		}
		if got := pool.take(2 * page); got != nil {
			t.Fatal("took a mapping of the wrong size")
		}
		reused := pool.take(page)
		if len(reused) != page || &reused[0] != &mapped[0] {
			t.Fatal("did not reuse the exact mapping")
		}
		time.Sleep(pool.ttl)
		synctest.Wait()
		if err := syscall.Munmap(reused); err != nil {
			t.Fatalf("the old timer released a borrowed mapping: %v", err)
		}

		idle := mapPage()
		pool.put(idle)
		time.Sleep(pool.ttl)
		synctest.Wait()
		if pool.take(page) != nil || pool.bytes != 0 {
			t.Fatal("expired mapping was still retained")
		}
		if err := syscall.Munmap(idle); err == nil {
			t.Fatal("expired mapping was still mapped")
		}
	})
}
