package cpu

import (
	"sync/atomic"
	"unsafe"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	if bf16amx.Available() {
		gemmF64AMX = gemmF64AMXCompute
	}
}

// Retain one packed left operand across calls. It can serve smaller shapes
// without per-P or GC-dependent eviction. Cache at most 16 MiB plus alignment.
const maxCachedAMXLeft = 2 << 20

var f64AMXLeftScratch atomic.Pointer[[]float64]

func gemmF64AMXCompute(a, b, out *tensor.Tensor, m, k, n int) bool {
	const rowTile, columnTile = 16, 32
	if m < 64 || n < 128 || k < 64 || m%rowTile != 0 || n%columnTile != 0 {
		return false
	}
	lda, transposedA, okA := hostmatmul.BLASLayout(a)
	ldb, transposedB, okB := hostmatmul.BLASLayout(b)
	if !okA || !okB {
		return false
	}
	x, w, c := a.Storage().F64()[a.Offset():], b.Storage().F64()[b.Offset():], out.Storage().F64()
	left := borrowF64AMXLeft(m * k)
	defer releaseF64AMXLeft(left)
	packed := alignF64GemmPanel(*left, m*k)
	parallelWork(m/rowTile, rowTile*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			row := tile * rowTile
			panel := packed[row*k:][:rowTile*k]
			packF64AMXPanel(panel, x, row, rowTile, k, lda, transposedA)
		}
	})
	// Each worker owns disjoint columns and reuses a single right panel.
	parallelWork(n/columnTile, columnTile*m*k, func(lo, hi int) {
		buffer := getF64GemmPack(k*columnTile + 32)
		defer putF64GemmPack(buffer)
		panel := alignF64GemmPanel(*buffer, k*columnTile)
		for tile := lo; tile < hi; tile++ {
			col := tile * columnTile
			packF64AMXPanel(panel, w, col, columnTile, k, ldb, !transposedB)
			for row := 0; row < m; row += rowTile {
				bf16amx.TileF64(&packed[row*k], &panel[0], &c[row*n+col], k, n)
			}
		}
	})
	return true
}

// Pack width adjacent output rows or columns into contiguous feature rows.
func packF64AMXPanel(dst, src []float64, start, width, features, stride int, featureMajor bool) {
	if featureMajor {
		for p := range features {
			copy(dst[p*width:][:width], src[p*stride+start:][:width])
		}
		return
	}
	// The narrower left panels fit the gather's 16-element column block.
	if width == 16 {
		strided.GatherMatrix(dst, src, features, width, 1, stride, start*stride)
		return
	}
	for i := range width {
		for p, value := range src[(start+i)*stride:][:features] {
			dst[p*width+i] = value
		}
	}
}

func borrowF64AMXLeft(n int) *[]float64 {
	if n <= maxCachedAMXLeft {
		if buffer := f64AMXLeftScratch.Swap(nil); buffer != nil && len(*buffer) >= n+32 {
			return buffer
		}
	}
	buf := make([]float64, n+32)
	return &buf
}

func releaseF64AMXLeft(buf *[]float64) {
	if len(*buf) > maxCachedAMXLeft+32 {
		return
	}
	old := f64AMXLeftScratch.Load()
	if old == nil || len(*old) < len(*buf) {
		f64AMXLeftScratch.CompareAndSwap(old, buf)
	}
}

// AMX pair loads require 128-byte alignment and quad loads require 256.
func alignF64GemmPanel(buf []float64, n int) []float64 {
	offset := int((-uintptr(unsafe.Pointer(unsafe.SliceData(buf))) & 255) / 8)
	return buf[offset : offset+n : offset+n]
}
