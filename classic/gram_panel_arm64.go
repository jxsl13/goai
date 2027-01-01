//go:build arm64 && !purego && !race

package classic

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

var gramPool sync.Pool

// Use the original parallel regression path for small feature counts,
// and the backend matrix product for wide serial PCA. In these regimes
// packing and dispatch cost more than the saved arithmetic.
func tryDenseGram(x [][]float64, mean, y []float64) ([]float64, int) {
	n, d := len(x), len(x[0])
	if n < 512 || d < 32 || d > 512 {
		return nil, 0
	}
	serial := runtime.GOMAXPROCS(0) == 1 || parallel.Workers() == 1
	size := d
	if y != nil {
		if !serial && d <= olsGramLimit {
			return nil, 0
		}
		size += 2
	} else if serial && d > 160 || !serial && d <= pcaTallLimit {
		return nil, 0
	}
	data, stride := gramStorage(size)
	denseGramPanel(data, stride, x, mean, y)
	return data, stride
}

// Form the lower triangle in disjoint four-row bands. Center for PCA
// or append the intercept and target for regression. The final rows
// and columns are padded for complete four-by-eight tiles.
func denseGramPanel(data []float64, stride int, x [][]float64, mean, y []float64) {
	groups := len(data) / stride / 4
	workers := min(groups, parallel.Workers(), runtime.GOMAXPROCS(0))
	if workers == 1 {
		var panel [4096]float64
		for start := 0; start < len(x); {
			count := min(len(x)-start, len(panel)/stride)
			packGram(panel[:], stride, x, mean, y, start, 0, count)
			gramCov4x8(&data[0], &panel[0], &panel[0], count, stride, 0, 4*groups)
			start += count
		}
		return
	}
	var next atomic.Int64
	ptr, _ := gramPool.Get().(*[1 << 18]float64)
	if ptr == nil {
		ptr = new([1 << 18]float64)
	}
	defer gramPool.Put(ptr)
	var start, count int
	pack := func(lo, hi int) {
		packGram(ptr[:], stride, x, mean, y, start, lo, hi)
	}
	// Assign the longest rows first so faster cores can claim extra work.
	update := func(_, _ int) {
		batch := min(128, 8192/stride)
		for {
			last := 4 * (groups + 1 - int(next.Add(1)))
			if last <= 0 {
				return
			}
			first := last - 4
			for i := 0; i < count; i += batch {
				gramCov4x8(&data[first*stride], &ptr[i*stride], &ptr[i*stride], min(count-i, batch), stride, first, last)
			}
		}
	}
	for start < len(x) {
		count = min(len(x)-start, len(ptr)/stride)
		parallel.Rows(count, pack)
		next.Store(0)
		parallel.Rows(workers, update)
		start += count
	}
}

func packGram(panel []float64, stride int, x [][]float64, mean, y []float64, start, lo, hi int) {
	d := len(x[0])
	for i := lo; i < hi; i++ {
		r := x[start+i][:d]
		dst := panel[i*stride:][:stride]
		if mean != nil {
			for j, v := range mean {
				dst[j] = r[j] - v
			}
		} else {
			copy(dst, r)
			dst[d] = 1
			dst[d+1] = y[start+i]
		}
	}
}

// Size for four output rows and eight input columns per tile. Avoid
// power-of-two strides that map many observations to the same cache set.
func gramStorage(size int) ([]float64, int) {
	stride := (size + 7) &^ 7
	if stride%64 == 0 {
		stride += 8
	}
	return make([]float64, ((size+3)&^3)*stride), stride
}

//go:noescape
func pcaSum4(dst *float64, rows *[]float64, groups, width int)

func pcaSumPrefix(mean []float64, x [][]float64) int {
	width := len(mean)
	if width < 8 || width > 4096 || len(x) < 4 {
		return 0
	}
	n := len(x) &^ 3
	for start := 0; start < n; {
		count := min(n-start, 1024)
		pcaSum4(&mean[0], &x[start], count/4, width)
		start += count
	}
	return n
}
