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

// Keep a packing buffer for each of the two concurrent gradient products.
// Each slot holds at most 16 MiB plus alignment padding.
const maxCachedAMXScratch = 2 << 20

var f64AMXScratch [2]atomic.Pointer[[]float64]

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
	x := a.Storage().F64()[a.Offset():]
	product := amxProjection[float64]{
		weight: b.Storage().F64()[b.Offset():], stride: ldb, featureMajor: !transposedB,
		out: out.Storage().F64(),
	}
	runF64AMX(x, lda, transposedA, m, k, n, []amxProjection[float64]{product})
	return true
}

type amxProjection[T float32 | float64] struct {
	weight, out  []T
	stride       int
	featureMajor bool
}

func runF64AMX(x []float64, stride int, featureMajor bool, m, k, n int, projections []amxProjection[float64]) {
	const rowTile, columnTile = 16, 32
	left := borrowF64AMXScratch(m * k)
	defer releaseF64AMXScratch(left)
	packed := alignF64GemmPanel(*left, m*k)
	parallelWork(m/rowTile, rowTile*k, func(lo, hi int) {
		for tile := lo; tile < hi; tile++ {
			row := tile * rowTile
			panel := packed[row*k:][:rowTile*k]
			packF64AMXPanel(panel, x, row, rowTile, k, stride, featureMajor)
		}
	})
	// Each worker owns disjoint columns and reuses a single right panel.
	columns := n / columnTile
	parallelWork(columns*len(projections), columnTile*m*k, func(lo, hi int) {
		buffer := getF64GemmPack(k*columnTile + 32)
		defer putF64GemmPack(buffer)
		panel := alignF64GemmPanel(*buffer, k*columnTile)
		for tile := lo; tile < hi; tile++ {
			projection := projections[tile/columns]
			col := tile % columns * columnTile
			packF64AMXPanel(panel, projection.weight, col, columnTile, k, projection.stride, projection.featureMajor)
			for row := 0; row < m; row += rowTile {
				bf16amx.TileF64(&packed[row*k], &panel[0], &projection.out[row*n+col], k, n)
			}
		}
	})
}

//go:noescape
func packF64AMXTranspose(dst, src *float64, width, features, stride int)

// Pack width adjacent output rows or columns into contiguous feature rows.
func packF64AMXPanel(dst, src []float64, start, width, features, stride int, featureMajor bool) {
	if featureMajor {
		for p := range features {
			copy(dst[p*width:][:width], src[p*stride+start:][:width])
		}
		return
	}
	if width%4 == 0 && features >= 64 && features%4 == 0 {
		// Complete a cache-sized span before advancing to the next features.
		const featuresPerBlock = 128
		for p := 0; p < features; p += featuresPerBlock {
			packF64AMXTranspose(&dst[p*width], &src[start*stride+p], width, min(features-p, featuresPerBlock), stride)
		}
		return
	}
	// The narrower left panels fit the gather's 16-element column block.
	if width == 16 {
		strided.GatherMatrix(dst, src, features, width, width, 1, stride, start*stride)
		return
	}
	for i := range width {
		for p, value := range src[(start+i)*stride:][:features] {
			dst[p*width+i] = value
		}
	}
}

func borrowF64AMXScratch(n int) *[]float64 {
	need := n + 32
	if n <= maxCachedAMXScratch {
		var slot *atomic.Pointer[[]float64]
		var best *[]float64
		for i := range f64AMXScratch {
			entry := &f64AMXScratch[i]
			if buffer := entry.Load(); buffer != nil && len(*buffer) >= need &&
				(best == nil || len(*buffer) < len(*best)) {
				slot, best = entry, buffer
			}
		}
		if best != nil && slot.CompareAndSwap(best, nil) {
			return best
		}
	}
	buf := make([]float64, need)
	return &buf
}

func releaseF64AMXScratch(buf *[]float64) {
	if len(*buf) > maxCachedAMXScratch+32 {
		return
	}
	var slot *atomic.Pointer[[]float64]
	var smallest *[]float64
	for i := range f64AMXScratch {
		entry := &f64AMXScratch[i]
		old := entry.Load()
		if old == nil {
			if entry.CompareAndSwap(nil, buf) {
				return
			}
		} else if smallest == nil || len(*old) < len(*smallest) {
			slot, smallest = entry, old
		}
	}
	if smallest != nil && len(*buf) > len(*smallest) {
		slot.CompareAndSwap(smallest, buf)
	}
}

// AMX pair loads require 128-byte alignment and quad loads require 256.
func alignF64GemmPanel(buf []float64, n int) []float64 {
	offset := int((-uintptr(unsafe.Pointer(unsafe.SliceData(buf))) & 255) / 8)
	return buf[offset : offset+n : offset+n]
}
