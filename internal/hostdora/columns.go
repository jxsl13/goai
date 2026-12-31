// Package hostdora computes independent FP32 DoRA columns in row order.
package hostdora

import (
	"math"

	"github.com/jxsl13/goai/internal/simd"
)

// Weights normalizes columns [lo,hi) of v, saving their norms.
// With a base, first replace each low-rank product by alpha*product+base.
// Scratch slices and m are local to the band. Matrices span all rows.
func Weights(dst, v, base, m []float32, norms []float64, alpha float64, rows, cols, lo, hi int) {
	clear(norms)
	for i := range rows {
		start, end := i*cols+lo, i*cols+hi
		row := v[start:end]
		if base == nil {
			simd.AccumulateRowF32(norms, row, row)
		} else {
			update(row, base[start:end], norms, alpha)
		}
	}
	positive := true
	for j, ss := range norms {
		norms[j] = math.Sqrt(ss)
		positive = positive && norms[j] > 0
	}
	for i := range rows {
		start, end := i*cols+lo, i*cols+hi
		normalize(dst[start:end], v[start:end], m, norms, positive)
	}
}

func update(v, base []float32, norms []float64, alpha float64) {
	for j := updatePrefix(v, base, norms, alpha); j < len(v); j++ {
		val := v[j]
		x := float32(alpha*float64(val) + float64(base[j]))
		v[j] = x
		norms[j] += float64(x) * float64(x)
	}
}

func normalize(dst, v, m []float32, norms []float64, positive bool) {
	if positive {
		for j := normalizePrefix(dst, v, m, norms); j < len(v); j++ {
			val := v[j]
			dst[j] = float32(float64(m[j]) * float64(val) / norms[j])
		}
		return
	}
	for j, val := range v {
		if n := norms[j]; n > 0 {
			dst[j] = float32(float64(m[j]) * float64(val) / n)
		} else {
			dst[j] = 0
		}
	}
}

// Gradient differentiates through the column norms. A nil norms slice
// requests recomputation with private scratch. Otherwise consume the workspace's
// saved norms. dst may equal g. Only the workspace scales the rounded dV.
func Gradient(dst, v, g, m, dm []float32, norms, dots, scales []float64, alpha float32, rows, cols, lo, hi int) {
	saved := norms != nil
	if !saved {
		width := hi - lo
		scratch := make([]float64, 3*width)
		norms, dots, scales = scratch[:width], scratch[width:2*width], scratch[2*width:]
	} else {
		clear(dots)
	}
	for i := range rows {
		start, end := i*cols+lo, i*cols+hi
		row := v[start:end]
		if !saved {
			simd.AccumulateRowF32(norms, row, row)
		}
		simd.AccumulateRowF32(dots, g[start:end], row)
	}
	positive := true
	for j, n := range norms {
		if !saved {
			n = math.Sqrt(n)
		}
		norms[j] = n * n
		if n != 0 {
			dm[j] = float32(dots[j] / n)
			scales[j] = float64(m[j]) / n
		} else {
			dm[j] = 0
			positive = false
		}
	}
	for i := range rows {
		start, end := i*cols+lo, i*cols+hi
		direction(dst[start:end], v[start:end], g[start:end], norms, dots, scales, alpha, positive)
	}
}

func direction(dst, v, g []float32, squares, dots, scales []float64, alpha float32, positive bool) {
	start := 0
	if positive {
		start = directionPrefix(dst, v, g, squares, dots, scales, alpha)
	}
	for j := start; j < len(v); j++ {
		val := v[j]
		var dv float32
		if positive || squares[j] != 0 {
			dv = float32(scales[j] * (float64(g[j]) - float64(val)*dots[j]/squares[j]))
		}
		dst[j] = dv * alpha
	}
}
