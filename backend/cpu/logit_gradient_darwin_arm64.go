//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

// A short batch of vocabulary gradients multiplies a transposed head.
// Keep FP64 accumulators across feature panels so no partial sum is
// rounded or reassociated. Workers own disjoint output columns.
func logitGradientAMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	if !bf16amx.Available() {
		return false
	}
	lda, ldb := a.Strides()[0], b.Strides()[1]
	const block = gradientFeatures
	const group = 4
	const rows, cols = 16, 32
	x := a.Storage().F32()[a.Offset():]
	w := b.Storage().F32()[b.Offset():]
	y := out.Storage().F32()[:m*n]
	padded := (m + rows - 1) &^ (rows - 1)
	parallelWork(n/cols, m*k*cols, func(lo, hi int) {
		size := (padded+cols)*block + padded*cols*group
		buf := getF64GemmPack(size + 32)
		defer putF64GemmPack(buf)
		data := alignF64GemmPanel(*buf, size)
		left, right, sums := data[:padded*block], data[padded*block:][:cols*block], data[(padded+cols)*block:]
		for first := lo; first < hi; first += group {
			end := min(first+group, hi)
			for base := 0; base < k; base += block {
				count := min(block, k-base)
				for r := 0; r < m; r += rows {
					if m < rows {
						packShortGradient(left, x[base:], m, count, lda)
					} else {
						// Overlap the last panel with its predecessor to keep the
						// packer vectorized. Only its new rows are written below.
						packWidenedAMXPanel(left[r*block:], x[base:], min(r, m-rows), rows, count, lda, false)
					}
				}
				for t := first; t < end; t++ {
					packWidenedAMXPanel(right, w[base:], t*cols, cols, count, ldb, false)
					for r := 0; r < m; r += rows {
						tile := sums[((t-first)*padded+r)*cols:][:rows*cols]
						acc := &tile[0]
						if base == 0 {
							bf16amx.TileF64(&left[r*block], &right[0], acc, count, cols)
						} else {
							bf16amx.TileF64Add(&left[r*block], &right[0], acc, count, cols)
						}
						if base+count == k {
							skip := 0
							if r != 0 {
								skip = padded - m
							}
							narrowAMXTileF32(&y[r*n+t*cols], &tile[skip*cols], n, min(m-r, rows))
						}
					}
				}
			}
		}
	})
	return validNarrowMatmulResult(out)
}

const gradientFeatures = 512

func packShortGradient(dst []float64, x []float32, m, count, stride int) {
	var src [16 * gradientFeatures]float32
	for i := range m {
		copy(src[i*gradientFeatures:][:count], x[i*stride:][:count])
	}
	packWidenedAMXPanel(dst, src[:], 0, 16, count, gradientFeatures, false)
}
