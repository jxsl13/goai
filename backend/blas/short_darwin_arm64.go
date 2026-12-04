//go:build blas && cgo && darwin && arm64

package blas

import (
	"os"
	"runtime"
	"strconv"
	"syscall"
	"unsafe"

	"github.com/jxsl13/goai/internal/parallel"
)

var accelerateWorkerLimit = func() int {
	limit := parallel.Workers()
	if n, err := strconv.Atoi(os.Getenv("VECLIB_MAXIMUM_THREADS")); err == nil && n > 0 {
		limit = min(limit, n)
	}
	return limit
}()

func init() {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	if err != nil || brand != "Apple M2 Pro" {
		return
	}
	limit := accelerateWorkerLimit
	attentionWorkerLimit = limit
	shortProduct = func(p multiplication) bool { return shortM2Pro(p, limit) }
}

func shortM2Pro(p multiplication, limit int) bool {
	if p.b.trans == 0 || p.m > 4 {
		return false
	}
	weights := int64(p.k) * int64(p.n)
	workers := min(limit, runtime.GOMAXPROCS(0))
	// Large transposed weights are bandwidth-bound. Give each worker a
	// contiguous range of weight rows and all the corresponding output columns.
	if weights >= 2<<20 && p.n >= 1024 && workers >= 4 {
		const width = 64
		blocks := (p.n + width - 1) / width
		workers = min(workers, blocks)
		parallel.Rows(workers, func(lo, hi int) {
			p.vectorRows(lo*blocks/workers*width, min(hi*blocks/workers*width, p.n))
		})
		return true
	}

	// Repeated GEMV reuses cache-resident weight rows. Beyond a few
	// input rows, GEMM amortizes its setup and uses the matrix units.
	if p.m < 2 || p.k < 512 || p.n < 256 || weights > 1<<20 || (p.f64 == 0 && p.m > 2) {
		return false
	}
	p.vectorRows(0, p.n)
	return true
}

// vectorRows computes [lo,hi) of every output row with independent GEMVs.
func (p multiplication) vectorRows(lo, hi int) {
	size := uintptr(4)
	if p.f64 != 0 {
		size = 8
	}
	rowStride := uintptr(p.a.ld)
	if p.a.trans != 0 {
		rowStride = 1
	}
	q := p
	q.m, q.n = 1, hi-lo
	q.b.data = unsafe.Add(p.b.data, uintptr(lo)*uintptr(p.b.ld)*size)
	for row := range p.m {
		q.a.data = unsafe.Add(p.a.data, uintptr(row)*rowStride*size)
		q.out = unsafe.Add(p.out, uintptr(row*p.n+lo)*size)
		q.run()
	}
}
