//go:build cgo && goexperiment.simd

package cpu

import (
	"runtime"
	"slices"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

// Limit idle mappings across training scopes. Active buffers are accounted
// against the caller's attention-cache budget by gptAttentionBackend.
var gptIdleAttentionMappings = attentionMappingPool{limit: 2 << 30, ttl: time.Second}

type attentionMappingPool struct {
	mu    sync.Mutex
	idle  []*idleAttentionMapping
	bytes int
	limit int
	ttl   time.Duration
}

type idleAttentionMapping struct {
	mapped []byte
	expiry *time.Timer
}

// Large probability matrices live outside the Go heap and can reuse mappings
// from recent evaluations. Small full matrices reuse the existing heap pool.
// Partial matrices stay mapped so these budgets can use the consuming tape.
func mapGPTAttentionRows(count int, partial bool) (*[]float32, func()) {
	const minMappedElements = (256 << 20) / 4
	if count < minMappedElements && !partial {
		return nil, nil
	}
	size := count * 4
	mapped := gptIdleAttentionMappings.take(size)
	if mapped == nil {
		var err error
		mapped, err = syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		if err != nil {
			return nil, nil
		}
	}
	data := unsafe.Slice((*float32)(unsafe.Pointer(&mapped[0])), count)
	cleanup := runtime.AddCleanup(&data, unmapGPTAttentionRows, mapped)
	return &data, func() {
		cleanup.Stop()
		gptIdleAttentionMappings.put(mapped)
		runtime.KeepAlive(&data)
	}
}

func unmapGPTAttentionRows(mapped []byte) { _ = syscall.Munmap(mapped) }

func (p *attentionMappingPool) take(size int) []byte {
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := len(p.idle) - 1; i >= 0; i-- {
		entry := p.idle[i]
		if len(entry.mapped) == size {
			entry.expiry.Stop()
			return p.remove(i)
		}
	}
	return nil
}

func (p *attentionMappingPool) put(mapped []byte) {
	p.mu.Lock()
	if len(mapped) > p.limit-p.bytes {
		p.mu.Unlock()
		unmapGPTAttentionRows(mapped)
		return
	}
	entry := &idleAttentionMapping{mapped: mapped}
	p.idle = append(p.idle, entry)
	p.bytes += len(mapped)
	entry.expiry = time.AfterFunc(p.ttl, func() { p.expire(entry) })
	p.mu.Unlock()
}

func (p *attentionMappingPool) expire(entry *idleAttentionMapping) {
	p.mu.Lock()
	i := slices.Index(p.idle, entry)
	if i < 0 {
		p.mu.Unlock()
		return // A borrower already took this mapping.
	}
	mapped := p.remove(i)
	p.mu.Unlock()
	unmapGPTAttentionRows(mapped)
}

// remove transfers ownership to the caller. The caller holds p.mu.
func (p *attentionMappingPool) remove(i int) []byte {
	mapped := p.idle[i].mapped
	p.idle = slices.Delete(p.idle, i, i+1)
	p.bytes -= len(mapped)
	return mapped
}
