//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// matmulWidenedF32AMX preserves the default float32 matmul's float64
// accumulation in feature order. Widening makes each finite product exact.
func matmulWidenedF32AMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	const rowTile, columnTile = 16, 32
	if !bf16amx.Available() || m < rowTile || n < columnTile || k < 32 || m%rowTile != 0 || n%columnTile != 0 {
		return false
	}
	lda, transposedA, okA := hostmatmul.BLASLayout(a)
	ldb, transposedB, okB := hostmatmul.BLASLayout(b)
	if !okA || !okB {
		return false
	}
	x := a.Storage().F32()[a.Offset():]
	projection := amxProjection[float32]{
		weight: b.Storage().F32()[b.Offset():], stride: ldb, featureMajor: !transposedB,
		out: out.Storage().F32()[:m*n],
	}
	return runWidenedF32AMX(x, lda, transposedA, m, k, n, []amxProjection[float32]{projection})
}

func runWidenedF32AMX(x []float32, stride int, featureMajor bool, m, k, n int, projections []amxProjection[float32]) bool {
	const rowTile, columnTile = 16, 32
	left := borrowF64AMXScratch(m * k)
	defer releaseF64AMXScratch(left)
	packed := alignF64GemmPanel(*left, m*k)
	parallelWork(m/rowTile, rowTile*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			row := tile * rowTile
			packWidenedAMXPanel(packed[row*k:][:rowTile*k], x, row, rowTile, k, stride, featureMajor)
		}
	})
	columns := n / columnTile
	parallelWork(columns*len(projections), columnTile*m*k, func(lo, hi int) {
		buffer := getF64GemmPack(k*columnTile + rowTile*columnTile + 32)
		defer putF64GemmPack(buffer)
		aligned := alignF64GemmPanel(*buffer, (k+rowTile)*columnTile)
		panel, result := aligned[:k*columnTile], aligned[k*columnTile:]
		for tile := lo; tile < hi; tile++ {
			projection := projections[tile/columns]
			col := tile % columns * columnTile
			packWidenedAMXPanel(panel, projection.weight, col, columnTile, k, projection.stride, projection.featureMajor)
			for row := 0; row < m; row += rowTile {
				bf16amx.TileF64(&packed[row*k], &panel[0], &result[0], k, columnTile)
				narrowAMXTileF32(&projection.out[row*n+col], &result[0], n)
			}
		}
	})
	// Replay exceptional products with the ordinary kernel's NaN payload rules.
	for _, projection := range projections {
		// Infinities are valid outputs. Inspect exceptional results for NaN only.
		if simd.AllFiniteF32(projection.out) {
			continue
		}
		for _, v := range projection.out {
			if v != v {
				return false
			}
		}
	}
	return true
}

//go:noescape
func packWidenedAMXRows(dst *float64, src *float32, width, features, stride int)

//go:noescape
func packWidenedAMXTranspose(dst *float64, src *float32, width, features, stride int)

//go:noescape
func narrowAMXTileF32(dst *float32, src *float64, stride int)

func packWidenedAMXPanel(dst []float64, src []float32, start, width, features, stride int, featureMajor bool) {
	if featureMajor {
		packWidenedAMXRows(&dst[0], &src[start], width, features, stride)
		return
	}
	prefix := features &^ 3
	packWidenedAMXTranspose(&dst[0], &src[start*stride], width, prefix, stride)
	for p := prefix; p < features; p++ {
		row := dst[p*width:][:width]
		for i := range row {
			row[i] = float64(src[(start+i)*stride+p])
		}
	}
}
