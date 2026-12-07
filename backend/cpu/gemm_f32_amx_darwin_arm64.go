//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

// matmulWidenedF32AMX preserves the default float32 matmul's float64
// accumulation in feature order. Widening makes each finite product exact.
func matmulWidenedF32AMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	const rowTile, columnTile = 16, 32
	if !bf16amx.Available() || m < 64 || n < 128 || k < 64 || m%rowTile != 0 || n%columnTile != 0 {
		return false
	}
	lda, transposedA, okA := hostmatmul.BLASLayout(a)
	ldb, transposedB, okB := hostmatmul.BLASLayout(b)
	if !okA || !okB {
		return false
	}
	x, w, c := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()[:m*n]
	left := borrowF64AMXScratch(m * k)
	defer releaseF64AMXScratch(left)
	packed := alignF64GemmPanel(*left, m*k)
	parallelWork(m/rowTile, rowTile*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			row := tile * rowTile
			packWidenedAMXPanel(packed[row*k:][:rowTile*k], x, row, rowTile, k, lda, transposedA)
		}
	})
	parallelWork(n/columnTile, columnTile*m*k, func(lo, hi int) {
		buffer := getF64GemmPack(k*columnTile + rowTile*columnTile + 32)
		defer putF64GemmPack(buffer)
		aligned := alignF64GemmPanel(*buffer, (k+rowTile)*columnTile)
		panel, result := aligned[:k*columnTile], aligned[k*columnTile:]
		for tile := lo; tile < hi; tile++ {
			col := tile * columnTile
			packWidenedAMXPanel(panel, w, col, columnTile, k, ldb, !transposedB)
			for row := 0; row < m; row += rowTile {
				bf16amx.TileF64(&packed[row*k], &panel[0], &result[0], k, columnTile)
				for i := range rowTile {
					dst := c[(row+i)*n+col:][:columnTile]
					for j, v := range result[i*columnTile:][:columnTile] {
						dst[j] = float32(v)
					}
				}
			}
		}
	})
	// Replay exceptional products with the ordinary kernel's NaN payload rules.
	for _, v := range c {
		if v != v {
			return false
		}
	}
	return true
}

func packWidenedAMXPanel(dst []float64, src []float32, start, width, features, stride int, featureMajor bool) {
	if featureMajor {
		for p := range features {
			row := dst[p*width:][:width]
			for i, v := range src[p*stride+start:][:width] {
				row[i] = float64(v)
			}
		}
		return
	}
	const featuresPerBlock = 128
	for block := 0; block < features; block += featuresPerBlock {
		end := min(block+featuresPerBlock, features)
		for i := range width {
			for p, v := range src[(start+i)*stride+block:][:end-block] {
				dst[(block+p)*width+i] = float64(v)
			}
		}
	}
}
