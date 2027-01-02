//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

type widenedGemmOperand struct {
	data       []float32
	stride     int
	transposed bool
}

func matmulWidenedF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	// Give the narrow matrix tile first choice only for longer
	// adapter gradients. The short head kernel wins on short batches.
	tryFirst := narrowGradientAMX(a, b, m, k, n)
	if tryFirst && matmulWidenedF32AMX(a, b, out, m, k, n) {
		return true
	}
	if (k <= 12 || n == 8 || n == 16) && shortHeadGradient(a, b, out, m, k, n) {
		return true
	}
	if !tryFirst && matmulWidenedF32AMX(a, b, out, m, k, n) {
		return true
	}
	return matmulWidenedF32NEON(a, b, out, m, k, n)
}

func narrowGradientAMX(a, b *tensor.Tensor, m, k, n int) bool {
	return (n == 16 || n == 8 && k == 128) && m >= 256 && m <= 512 && m%16 == 0 && k >= 64 && k <= 128 &&
		a.Strides()[0] == 1 && b.Strides()[1] == 1
}

// matmulWidenedF32NEON widens each input once and runs the float64 tile in
// ascending feature order. Products of finite float32 values are representable
// exactly in float64, including subnormal inputs.
func matmulWidenedF32NEON(a, b, out *tensor.Tensor, m, k, n int) bool {
	// Below this crossover the portable loop avoids the cost of packing.
	const minWork = 1 << 18
	// One or two full register panels cover common adapter ranks.
	narrow := (n == 8 || n == 16) && m >= 16 && m <= 512 && k >= 128 && k <= 4096
	// The gradient of a tall adapter is d(AB) Bᵀ. A column split
	// would leave at most two workers busy and widen the entire left side.
	tall := (n == 8 || n == 16) && m >= 512 && m%4 == 0 && k >= 128 && k <= 4096 &&
		a.Strides()[1] == 1 && b.Strides()[0] == 1
	if !tall && !narrow && (m < 16 || k < 64 || n < 64 || int64(m)*int64(k)*int64(n) < minWork) {
		return false
	}
	lda, ta, ok := hostmatmul.BLASLayout(a)
	if !ok {
		return false
	}
	ldb, tb, ok := hostmatmul.BLASLayout(b)
	if !ok {
		return false
	}
	left := widenedGemmOperand{a.Storage().F32()[a.Offset():], lda, ta}
	right := widenedGemmOperand{b.Storage().F32()[b.Offset():], ldb, tb}
	dst := out.Storage().F32()[:m*n]

	const tileRows, tileCols = 4, 8
	if tall && !ta && tb {
		return tallAdapterGradient(left, right, dst, m, k, n)
	}
	paddedRows := (m + tileRows - 1) &^ (tileRows - 1)
	widened := getF64GemmPack(paddedRows * k)
	defer putF64GemmPack(widened)
	clear((*widened)[m*k:])
	// A barrier for just one or two short panels costs more than the work.
	schedule := parallelWork
	if narrow && m*k*n <= 1<<20 {
		schedule = func(count, _ int, work func(int, int)) { work(0, count) }
	}
	schedule(m, k, func(lo, hi int) {
		left.widenRows(*widened, lo, hi, k)
	})

	panels := (n + tileCols - 1) / tileCols
	schedule(panels, tileCols*m*k, func(lo, hi int) {
		pack := getF64GemmPack(k * tileCols)
		defer putF64GemmPack(pack)
		for panel := lo; panel < hi; panel++ {
			col := panel * tileCols
			cols := min(tileCols, n-col)
			right.packPanel(*pack, k, col, cols)
			for i := 0; i < m; i += tileRows {
				storeWidenedTile((*widened)[i*k:], *pack, dst[i*n+col:], k, n, min(tileRows, m-i), cols)
			}
		}
	})
	// Floating-point instructions can select distinct NaN payloads. Replay
	// the ordinary kernel when an exceptional product reaches the output.
	for _, v := range dst {
		if v != v {
			return false
		}
	}
	return true
}

func (a widenedGemmOperand) widenRows(dst []float64, lo, hi, k int) {
	if !a.transposed {
		for i := lo; i < hi; i++ {
			row := dst[i*k:][:k]
			for p, value := range a.data[i*a.stride:][:k] {
				row[p] = float64(value)
			}
		}
		return
	}
	const tileRows = 8
	for start := lo; start < hi; start += tileRows {
		rows := min(tileRows, hi-start)
		for p := range k {
			for i, value := range a.data[p*a.stride+start:][:rows] {
				dst[(start+i)*k+p] = float64(value)
			}
		}
	}
}

func (b widenedGemmOperand) packPanel(dst []float64, k, column, cols int) {
	const tileCols = 8
	if cols < tileCols {
		clear(dst)
	}
	if b.transposed {
		for j := range cols {
			for p, value := range b.data[(column+j)*b.stride:][:k] {
				dst[p*tileCols+j] = float64(value)
			}
		}
		return
	}
	for p := range k {
		row := dst[p*tileCols:][:cols]
		for j, value := range b.data[p*b.stride+column:][:cols] {
			row[j] = float64(value)
		}
	}
}

func storeWidenedTile(a, b []float64, out []float32, k, stride, rows, cols int) {
	if rows == 4 && cols == 8 {
		gemmF64ToF32Tile4x8Neon(&a[0], &b[0], &out[0], k, k, 8, stride)
		return
	}
	var tile [4 * 8]float32
	gemmF64ToF32Tile4x8Neon(&a[0], &b[0], &tile[0], k, k, 8, 8)
	for r := range rows {
		copy(out[r*stride:][:cols], tile[r*8:][:cols])
	}
}

// tallAdapterGradient packs B once. Each worker widens four rows of
// the gradient at a time and uses them across all rank columns.
func tallAdapterGradient(left, right widenedGemmOperand, dst []float32, m, k, n int) bool {
	const rows, cols = 4, 8
	packed := getF64GemmPack(k * n)
	defer putF64GemmPack(packed)
	for col := 0; col < n; col += cols {
		right.packPanel((*packed)[col*k:], k, col, cols)
	}
	parallelWork(m/rows, rows*k*n, func(lo, hi int) {
		buf := getF64GemmPack(rows * k)
		defer putF64GemmPack(buf)
		for i := lo * rows; i < hi*rows; i += rows {
			band := left
			band.data = left.data[i*left.stride:]
			band.widenRows(*buf, 0, rows, k)
			for col := 0; col < n; col += cols {
				storeWidenedTile(*buf, (*packed)[col*k:], dst[i*n+col:], k, n, rows, cols)
			}
		}
	})
	for _, v := range dst {
		if v != v {
			return false
		}
	}
	return true
}
