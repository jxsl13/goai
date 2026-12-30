package classic

import (
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/internal/parallel"
)

// Temporary feature-major panels never escape into a fitted model.
var pcaPanelPool = sync.Pool{New: func() any { return new([]float64) }}

func withPCAPanel(d, width int, work func([]float64)) {
	buf := pcaPanelPool.Get().(*[]float64)
	if cap(*buf) < d*width {
		*buf = make([]float64, d*width)
	}
	work((*buf)[:d*width])
	if cap(*buf) <= 1<<18 {
		pcaPanelPool.Put(buf)
	}
}

// Reduce Xᵀ in panels. Previous reflectors are applied to all columns
// in a panel together, in the same order as the scalar reduction.
func pcaQR(data, upper, beta []float64, n, d int) {
	withPCAPanel(d, linalg.QRPitch(min(n, 16)), func(buf []float64) {
		for start := 0; start < n; start += 16 {
			width := min(n-start, 16)
			pitch := linalg.QRPitch(width)
			panel := buf[:pitch*d]
			for j := range width {
				for i, x := range data[(start+j)*d:][:d] {
					panel[i*pitch+j] = x
				}
			}
			for k := range start {
				if beta[k] != 0 {
					linalg.ReflectPanel(panel[k*pitch:], data[k*d+k:][:d-k], beta[k], pitch)
				}
			}
			for j := range width {
				col := start + j
				for i := range col {
					upper[i*n+col] = panel[i*pitch+j]
				}
				h := data[col*d+col:][:d-col]
				var scale float64
				for i := range h {
					v := panel[(col+i)*pitch+j]
					h[i] = v
					scale = max(scale, math.Abs(v))
				}
				if scale == 0 {
					continue
				}
				var norm float64
				for i := range h {
					h[i] /= scale
					norm += h[i] * h[i]
				}
				alpha := -math.Copysign(math.Sqrt(norm), h[0])
				upper[col*n+col] = alpha * scale
				h[0] -= alpha
				beta[col] = 1 / (-alpha * h[0])
				if j+1 < width {
					linalg.ReflectPanel(panel[col*pitch:], h, beta[col], pitch)
				}
			}
		}
	})
}

func pcaQRComponents(data, beta []float64, u [][]float64, n, d, k int) [][]float64 {
	rows := make([][]float64, k)
	out := make([]float64, d*k)
	work := func(lo, hi int) {
		withPCAPanel(d, linalg.QRPitch(min(k, 16)), func(buf []float64) {
			for block := lo; block < hi; block++ {
				start := block * 16
				width := min(k-start, 16)
				pitch := linalg.QRPitch(width)
				panel := buf[:pitch*d]
				clear(panel)
				for j := range width {
					c := start + j
					if c < n {
						for i, x := range u[c] {
							panel[i*pitch+j] = x
						}
					} else {
						panel[c*pitch+j] = 1
					}
				}
				for i := n - 1; i >= 0; i-- {
					if beta[i] != 0 {
						linalg.ReflectPanel(panel[i*pitch:], data[i*d+i:][:d-i], beta[i], pitch)
					}
				}
				for j := range width {
					c := start + j
					row := out[c*d : (c+1)*d : (c+1)*d]
					for i := range row {
						row[i] = panel[i*pitch+j]
					}
					rows[c] = row
				}
			}
		})
	}
	count := (k + 15) / 16
	if count > 1 && n*d*k >= 1<<17 {
		parallel.Rows(count, work)
	} else {
		work(0, count)
	}
	return rows
}
