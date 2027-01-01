package classic

import (
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// Only internally compressed copies use the pool. Never retain
// caller-supplied CSR slices or references to training rows.
var compressedRowsPool = sync.Pool{New: func() any { return new(CSR) }}

func releaseCompressedRows(a *CSR) {
	if cap(a.Values) <= 1<<16 && cap(a.RowPtr) <= 1<<16 {
		compressedRowsPool.Put(a)
	}
}

// A sample only rejects dense candidates. Verify every row before
// switching away from the dense kernel, including the magnitude guard
// that keeps all products and sums finite.
func compressSparseRows(x [][]float64) *CSR {
	n, d := len(x), len(x[0])
	var probe olsRow
	for i := range 8 {
		probe.scan(x[i*n/8], 0)
		if probe.count < 0 || probe.count > d/6 {
			return nil
		}
	}
	buf := olsIndexPool.Get().(*[]olsRow)
	if cap(*buf) < n {
		*buf = make([]olsRow, n)
	}
	if cap(*buf) <= 16384 {
		defer olsIndexPool.Put(buf)
	}
	idx := (*buf)[:n]
	parallel.Rows(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			idx[i].scan(x[i], 0)
		}
	})
	a := compressedRowsPool.Get().(*CSR)
	a.Cols = d
	if cap(a.RowPtr) < n+1 {
		a.RowPtr = make([]int, n+1)
	}
	a.RowPtr = a.RowPtr[:n+1]
	ptr := a.RowPtr
	for i := range idx {
		if idx[i].count < 0 {
			releaseCompressedRows(a)
			return nil
		}
		ptr[i+1] = ptr[i] + idx[i].count
	}
	if ptr[n] > n*d/8 {
		releaseCompressedRows(a)
		return nil
	}
	if cap(a.ColInd) < ptr[n] {
		a.ColInd = make([]int, ptr[n])
		a.Values = make([]float64, ptr[n])
	}
	a.ColInd = a.ColInd[:ptr[n]]
	a.Values = a.Values[:ptr[n]]
	for i, row := range x {
		for j, c := range idx[i].cols[:idx[i].count] {
			v := row[c]
			if math.Abs(v) > 1e140 {
				releaseCompressedRows(a)
				return nil
			}
			a.ColInd[ptr[i]+j] = int(c)
			a.Values[ptr[i]+j] = v
		}
	}
	return a
}
