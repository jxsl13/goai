//go:build !goexperiment.simd

package cpu

import (
	"math"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// matmulWidenedF32AMX preserves the default float32 matmul's float64
// accumulation in feature order. Widening makes each finite product exact.
func matmulWidenedF32AMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	const rowTile, columnTile = 16, 32
	// Wide vocabulary projections also benefit from a single padded row tile.
	short := m >= 8 && m < rowTile && n >= 128 && k >= 128 && k*n >= 1<<20
	if n == rowTile && m >= 64 && m <= 128 && m%columnTile == 0 && k >= 128 && k <= 512 && bf16amx.Available() {
		return narrowAdapterAMX(a, b, out, m, k, n)
	}
	if (n == 8 || n == 16) && m%rowTile == 0 && bf16amx.Available() {
		projection := m >= 16 && m <= 128 && k >= 128 && k <= 1024
		if projection || narrowGradientAMX(a, b, m, k, n) {
			return directNarrowAMX(a, b, out, m, k, n)
		}
	}
	if !bf16amx.Available() || n < columnTile || n%columnTile != 0 || k < 2 {
		return false
	}
	// Low-rank expansion and its weight gradient have a short
	// contraction or a short transposed left matrix, respectively.
	expansion := (k == 8 || k == 16) && m >= 8 && m <= 1024
	gradient := m == 8 && k >= 32 && k <= 1024 && a.Strides()[0] == 1
	adapter := (expansion || gradient) && n >= 128 && n <= 4096
	if !adapter && !compactProjection(m, k, n) && !short && (m < rowTile || m%rowTile != 0) {
		return false
	}
	lda, transposedA, okA := hostmatmul.BLASLayout(a)
	ldb, transposedB, okB := hostmatmul.BLASLayout(b)
	if !okA || !okB {
		return false
	}
	// For vocabulary reductions bound both the packed inputs and the
	// FP64 output tile storage by the existing cache budget.
	if !transposedA && transposedB && m >= 64 && m <= 512 && m%rowTile == 0 &&
		n >= 128 && n <= 1024 && k >= 8192 && m*k >= maxCachedAMXScratch {
		return wideLogitGradientAMX(a, b, out, m, k, n, lda, ldb)
	}
	if k < 32 && !adapter {
		if !transposedA || transposedB {
			return false
		}
		if m >= 4096 && n >= 128 {
			return runVocabularyRows(a, b, out, m, k, n, lda, ldb)
		}
		// Xᵀ dY reduces over the routed token count, often below 32.
		// The large vocabulary case keeps its existing column split.
		small := k >= 3 && m >= 64 && m <= 512 && n >= 64 && n <= 512
		if !small && (k < 8 || m < 64 || n < 4096) {
			return false
		}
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
	// Only the last tile can be partial. Pack full tiles using the
	// ordinary widening path and write back only live output rows.
	padded := (m + rowTile - 1) &^ (rowTile - 1)
	// Concurrent short expert projections would contend for the two
	// shared left-panel slots. Keep both panels in one worker-local loan,
	// with separate alignment slack for odd feature counts.
	expert := m <= 512 && k <= 512 && n <= 512 && (m <= 64 || k < 32)
	adapter := (k <= 16 && m <= 128 || m <= 16 && k <= 128) && n <= 2048
	compact := len(projections) == 1 && (expert || adapter) && m*k*n <= 1<<20
	var packed, local []float64
	if compact {
		split := padded*k + 32
		buf := getF64GemmPack(split + (k+rowTile)*columnTile + 32)
		defer putF64GemmPack(buf)
		packed = alignF64GemmPanel((*buf)[:split:split], padded*k)
		local = alignF64GemmPanel((*buf)[split:], (k+rowTile)*columnTile)
	} else if len(projections) == 1 && n <= 512 && padded*k <= 1<<16 {
		// Dense expert products still split columns across workers. Keep
		// their left panels in the pack pool too, bounded to 512 KiB plus
		// alignment slack per request. Each column worker borrows separately.
		left := getF64GemmPack(padded*k + 32)
		defer putF64GemmPack(left)
		packed = alignF64GemmPanel(*left, padded*k)
	} else {
		left := borrowF64AMXScratch(padded * k)
		defer releaseF64AMXScratch(left)
		packed = alignF64GemmPanel(*left, padded*k)
	}
	if m%rowTile != 0 {
		start := m / rowTile * rowTile
		tail := packed[start*k:]
		clear(tail)
		rs, cs, offset := 1, stride, start*stride
		if featureMajor {
			rs, cs, offset = stride, 1, start
		}
		strided.GatherMatrix(tail, x, k, m-start, rowTile, rs, cs, offset)
	}
	if m >= rowTile {
		parallelWork(m/rowTile, rowTile*k, func(lo, hi int) {
			for tile := lo; tile < hi; tile++ {
				row := tile * rowTile
				packWidenedAMXPanel(packed[row*k:][:rowTile*k], x, row, rowTile, k, stride, featureMajor)
			}
		})
	}
	columns := n / columnTile
	work := func(lo, hi int) {
		aligned := local
		if aligned == nil {
			buffer := getF64GemmPack((k+rowTile)*columnTile + 32)
			defer putF64GemmPack(buffer)
			aligned = alignF64GemmPanel(*buffer, (k+rowTile)*columnTile)
		}
		panel, result := aligned[:k*columnTile], aligned[k*columnTile:]
		for tile := lo; tile < hi; tile++ {
			projection := projections[tile/columns]
			col := tile % columns * columnTile
			packWidenedAMXPanel(panel, projection.weight, col, columnTile, k, projection.stride, projection.featureMajor)
			for row := 0; row < m; row += rowTile {
				bf16amx.TileF64(&packed[row*k], &panel[0], &result[0], k, columnTile)
				narrowAMXTileF32(&projection.out[row*n+col], &result[0], n, min(m-row, rowTile))
			}
		}
	}
	// Small single projections finish faster on the caller than with
	// a barrier per expert. Keep wide heads and shared QKV unchanged.
	if compact {
		work(0, columns)
	} else {
		parallelWork(columns*len(projections), columnTile*m*k, work)
	}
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

func packWidenedAMXPanel(dst []float64, src []float32, start, width, features, stride int, featureMajor bool) {
	if featureMajor {
		packWidenedAMXRows(&dst[0], &src[start], width, features, stride)
		return
	}
	prefix := features &^ 3
	if prefix != 0 {
		bf16amx.PackTransposeF32(&dst[0], &src[start*stride], width, prefix, stride)
	}
	for p := prefix; p < features; p++ {
		row := dst[p*width:][:width]
		for i := range row {
			row[i] = float64(src[(start+i)*stride+p])
		}
	}
}

// For a short contraction dYᵀ X, X fits in a small feature-major
// panel. Assign complete vocabulary rows to each worker. This keeps
// the output stores contiguous across tiles and avoids packing dY
// into a second vocabulary-sized buffer.
func runVocabularyRows(a, b, out *tensor.Tensor, m, k, n, lda, ldb int) bool {
	const rows, cols = 16, 32
	src := a.Storage().F32()[a.Offset():]
	right := b.Storage().F32()[b.Offset():]
	dst := out.Storage().F32()[:m*n]
	packed := borrowF64AMXScratch(n * k)
	defer releaseF64AMXScratch(packed)
	panels := alignF64GemmPanel(*packed, n*k)
	for j := 0; j < n; j += cols {
		packWidenedAMXRows(&panels[j*k], &right[j], cols, k, ldb)
	}
	var invalid atomic.Bool
	parallelWork(m/rows, rows*k*n, func(lo, hi int) {
		buf := getF64GemmPack(rows*k + rows*cols + 32)
		defer putF64GemmPack(buf)
		scratch := alignF64GemmPanel(*buf, rows*k+rows*cols)
		left, tmp := scratch[:rows*k], scratch[rows*k:]
		for i := lo * rows; i < hi*rows; i += rows {
			packWidenedAMXRows(&left[0], &src[i], rows, k, lda)
			for j := 0; j < n; j += cols {
				bf16amx.TileF64(&left[0], &panels[j*k], &tmp[0], k, cols)
				narrowAMXTileF32(&dst[i*n+j], &tmp[0], n, rows)
			}
		}
		band := dst[lo*rows*n : hi*rows*n]
		if !simd.AllFiniteF32(band) {
			for _, v := range band {
				if math.IsNaN(float64(v)) {
					invalid.Store(true)
					break
				}
			}
		}
	})
	return !invalid.Load()
}

// Compute (AB)ᵀ = BᵀAᵀ to fill one 16-row AMX panel for rank-16
// adapters. Only the small result is transposed. Each dot keeps ascending
// feature order and NaNs still replay on the original path.
func narrowAdapterAMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	lda, ta, oka := hostmatmul.BLASLayout(a)
	ldb, tb, okb := hostmatmul.BLASLayout(b)
	if !oka || !okb {
		return false
	}
	buf := getF32Raw(m * n)
	defer putF32(buf)
	projection := amxProjection[float32]{weight: a.Storage().F32()[a.Offset():], stride: lda, featureMajor: ta, out: *buf}
	if !runWidenedF32AMX(b.Storage().F32()[b.Offset():], ldb, !tb, n, k, m, []amxProjection[float32]{projection}) {
		return false
	}
	strided.TransposeF32(out.Storage().F32(), *buf, n, m, 0, m)
	return true
}

// Keep one right panel for the entire rank-8 or rank-16 product.
// Each tile is dense, so the existing 32-column converter can drain
// consecutive rows together without reading beyond the active tile.
func directNarrowAMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	lda, ta, oka := hostmatmul.BLASLayout(a)
	ldb, tb, okb := hostmatmul.BLASLayout(b)
	if !oka || !okb {
		return false
	}
	work := getF64GemmPack(16*k + n*k + 16*n + 32)
	defer putF64GemmPack(work)
	buf := alignF64GemmPanel(*work, 16*k+n*k+16*n)
	left, right, tile := buf[:16*k], buf[16*k:][:n*k], buf[(16+n)*k:]
	packWidenedAMXPanel(right, b.Storage().F32()[b.Offset():], 0, n, k, ldb, !tb)
	x := a.Storage().F32()[a.Offset():]
	dst := out.Storage().F32()[:m*n]
	for row := 0; row < m; row += 16 {
		packWidenedAMXPanel(left, x, row, 16, k, lda, ta)
		bf16amx.NarrowF64(&left[0], &right[0], &tile[0], k, n)
		narrowAMXTileF32(&dst[row*n], &tile[0], 32, n/2)
	}
	if !simd.AllFiniteF32(dst) {
		for _, v := range dst {
			if math.IsNaN(float64(v)) {
				return false
			}
		}
	}
	return true
}
