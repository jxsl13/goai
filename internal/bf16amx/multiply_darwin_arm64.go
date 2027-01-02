package bf16amx

import (
	"sync"
	"syscall"
	"unsafe"
)

const rowTile, columnTile = 16, 32
const maxBlockRows = 256

// Enable the quad-load kernel on physical M2 systems where macOS
// preserves AMX registers across operating-system preemption.
var available = func() bool {
	brand, err := syscall.Sysctl("machdep.cpu.brand_string")
	if err != nil {
		return false
	}
	switch brand {
	case "Apple M2", "Apple M2 Pro", "Apple M2 Max", "Apple M2 Ultra":
		guest, err := syscall.SysctlUint32("kern.hv_vmm_present")
		return err == nil && guest == 0
	}
	return false
}()

//go:noescape
func packBF16AMXFourColumns(packed *float64, weights *byte, k int)

// Available reports whether the physical machine supports the AMX kernels.
func Available() bool { return available }

// PackTransposeF64 transposes a strided FP64 panel. Width and
// feature count must both be positive multiples of four.
func PackTransposeF64(dst, src *float64, width, features, stride int) {
	TransposeBlockF64(dst, src, width, features, stride, width)
}

// TransposeBlockF64 transposes a rectangular FP64 tile with a
// separate output stride. Both dimensions must be multiples of four
// and positive. The source and destination tiles must be disjoint.
//
//go:noescape
func TransposeBlockF64(dst, src *float64, width, features, stride, dstStride int)

// PackTransposeF32 widens a strided FP32 panel into feature-major FP64
// storage for TileF64. Width must be 8, 16 or 32, features a positive
// multiple of four and stride the source row pitch in elements.
//
//go:noescape
func PackTransposeF32(dst *float64, src *float32, width, features, stride int)

// transposePanel uses the same geometry as PackTransposeF32 with FP32 output.
//
//go:noescape
func transposePanel(dst, src *float32, width, features, stride int)

// TileF64 stores one 16×32 product tile. The feature-major input panels
// have 16 and 32 float64 values per feature and are 128-byte and 256-byte
// aligned respectively. The output stride is in elements. k must be positive.
//
//go:noescape
func TileF64(activation, weights, output *float64, k, stride int)

// GramPanelF64 computes a 16 by 32 tile like TileF64, with a
// 32-element feature stride for both inputs. Activation points
// to either aligned half of a 32-wide panel.
//
//go:noescape
func GramPanelF64(activation, weights, output *float64, k, stride int)

// Gram16F64 forms a 16 by 16 Gram matrix from k positive rows
// of 16 FP64 values, with the input aligned to 128 bytes.
//
//go:noescape
func Gram16F64(panel, output *float64, k int)

// TileF64Strided is TileF64 with the same stride for weights and
// output. The stride must be a positive multiple of 32 elements.
//
//go:noescape
func TileF64Strided(activation, weights, output *float64, k, stride int)

// TileF64Add continues a TileF64 product from the current FP64 output.
// It has the same layout, alignment and positive k requirements as TileF64.
//
//go:noescape
func TileF64Add(activation, weights, output *float64, k, stride int)

//go:noescape
func packResidentBF16AMXEightColumns(packed *float64, weights *uint16, k int)

type amxBF16Scratch struct {
	weights []float64
	results [16*32 + 7]float64
}

var amxBF16Pool = sync.Pool{New: func() any { return new(amxBF16Scratch) }}

const amxBF16ActivationPoolLimit = 1 << 19

var amxBF16ActivationPool = sync.Pool{New: func() any { return new([]float64) }}

func borrowAMXBF16Activation(n int) ([]float64, *[]float64) {
	if n > amxBF16ActivationPoolLimit {
		return make([]float64, n), nil
	}
	holder := amxBF16ActivationPool.Get().(*[]float64)
	if cap(*holder) < n {
		*holder = make([]float64, n)
	}
	return (*holder)[:n], holder
}

func alignBF16AMXF64(values []float64, align int) []float64 {
	address := uintptr(unsafe.Pointer(&values[0]))
	offset := int(-address&uintptr(align-1)) / 8
	return values[offset:]
}

func alignF32(values []float32, n int) []float32 {
	address := uintptr(unsafe.Pointer(&values[0]))
	offset := int(-address&255) / 4
	return values[offset:][:n]
}

// MinKQuantRows is the standard AMX threshold for K-quant projections.
const MinKQuantRows = 16

// Eligible reports whether the physical processor and the matrix size
// can use the exact BF16 AMX path.
func Eligible(m, n, k int) bool {
	return eligible(m, n, k, 8192)
}

// EligibleQ50Direct selects Q5_0 matrices for the direct FP32 reduction.
func EligibleQ50Direct(n, k int) bool {
	return k <= 8192 && n%32 == 0 && eligibleShortQuant(n, k)
}

// EligibleQuant also admits partial projection tiles when there is
// enough work across columns to amortize the packing cost.
func EligibleQuant(m, n, k int) bool {
	if m >= MinKQuantRows {
		return eligible(m, n, k, 16384)
	}
	return m >= 2 && eligibleShortQuant(n, k)
}

func eligibleShortQuant(n, k int) bool {
	return available && n >= 128 && k >= 128 && k <= 16384 &&
		(n > 2048 || k > 2048) && n*k >= 1<<20
}

func eligible(m, n, k, maxWidth int) bool {
	if !available || m < MinKQuantRows || n < 128 ||
		k < 128 || k > maxWidth {
		return false
	}
	// Small partial tiles can spend more time packing than computing.
	if m < 32 && int64(m)*int64(n)*int64(k) < 1<<20 {
		return false
	}
	return true
}

// Raw multiplies F32 activations by canonical row-major BF16 weights.
// scalar computes the column tail and recomputes NaN results to preserve
// the raw kernel's exceptional-value payloads.
func Raw(input []float32, weights []byte, output []float32, m, n, k int,
	parallel func(int, int, func(int, int)), scalar func(row, column int) float32) {
	rowBytes := 2 * k
	multiply(input, output, m, n, k, parallel, func(column int, panel []float64) {
		for c := 0; c < columnTile; c += 4 {
			packBF16AMXFourColumns(&panel[c], &weights[(column+c)*rowBytes], k)
		}
	}, scalar)
}

// Packed multiplies F32 activations by BF16 weights packed into eight-column
// feature-major panels. It requires a whole number of 32-column output tiles.
func Packed(input []float32, weights []uint16, output []float32, m, n, k int,
	parallel func(int, int, func(int, int))) {
	multiply(input, output, m, n, k, parallel, func(column int, panel []float64) {
		for c := 0; c < columnTile; c += 8 {
			packResidentBF16AMXEightColumns(&panel[c], &weights[(column+c)*k], k)
		}
	}, nil)
}

func multiply(input, output []float32, m, n, k int,
	parallel func(int, int, func(int, int)), pack func(int, []float64), scalar func(int, int) float32) {
	// Reuse a bounded activation buffer across the blocks of a long prompt.
	// Keep a short remainder with the preceding block to avoid repacking
	// the weights for a single partial tile.
	const maxPackedInput = (maxBlockRows + rowTile) * 8192
	maxRows := maxPackedInput / k / rowTile * rowTile
	blockRows := min(maxBlockRows, maxRows)
	lastBlockRows := blockRows
	if tail := m % blockRows; m > blockRows && tail <= rowTile && blockRows+rowTile <= maxRows {
		lastBlockRows += tail
	}
	padded := ((min(m, lastBlockRows) + rowTile - 1) / rowTile) * rowTile
	activation, holder := borrowAMXBF16Activation(padded*k + 15)
	if holder != nil {
		defer amxBF16ActivationPool.Put(holder)
	}
	a := alignBF16AMXF64(activation, 128)
	for first := 0; first < m; {
		rows := min(blockRows, m-first)
		if m-first <= lastBlockRows {
			rows = m - first
		}
		multiplyBlock(input[first*k:], output[first*n:], a, first, rows, n, k, parallel, pack, scalar)
		first += rows
	}
}

func multiplyBlock(input, output []float32, a []float64, first, m, n, k int,
	parallel func(int, int, func(int, int)), pack func(int, []float64), scalar func(int, int) float32) {
	// Pack each input row once. Workers independently pack the current
	// weight panel and reuse it across every activation tile.
	padded := ((m + rowTile - 1) / rowTile) * rowTile
	if padded != m {
		for feature := range k {
			start := (padded-rowTile)*k + feature*rowTile
			clear(a[start+m%rowTile : start+rowTile])
		}
	}
	full := 0
	if k%4 == 0 {
		for ; full+rowTile <= m; full += rowTile {
			PackTransposeF32(&a[full*k], &input[full*k], rowTile, k, k)
		}
	}
	for row := full; row < m; row++ {
		panel, lane := row/rowTile, row%rowTile
		dst := a[panel*k*rowTile+lane:]
		for feature, value := range input[row*k:][:k] {
			dst[feature*rowTile] = float64(value)
		}
	}
	tiles := (n + columnTile - 1) / columnTile
	parallel(tiles, m*k*columnTile, func(lo, hi int) {
		work := amxBF16Pool.Get().(*amxBF16Scratch)
		defer amxBF16Pool.Put(work)
		need := k*columnTile + 31
		if cap(work.weights) < need {
			work.weights = make([]float64, need)
		}
		b := alignBF16AMXF64(work.weights[:need], 256)
		tile := alignBF16AMXF64(work.results[:], 64)
		for p := lo; p < hi; p++ {
			column := p * columnTile
			if column+columnTile > n {
				for row := range m {
					for c := column; c < n; c++ {
						output[row*n+c] = scalar(first+row, c)
					}
				}
				continue
			}
			pack(column, b)
			for row := 0; row < m; row += rowTile {
				TileF64(&a[row*k], &b[0], &tile[0], k, columnTile)
				for r := 0; r < min(rowTile, m-row); r++ {
					dst := output[(row+r)*n+column:][:columnTile]
					for c, value := range tile[r*columnTile:][:columnTile] {
						if value != value && scalar != nil {
							dst[c] = scalar(first+row+r, column+c)
						} else {
							dst[c] = float32(value)
						}
					}
				}
			}
		}
	})
}

// Dequantized multiplies F32 input by weights decoded into temporary F32
// rows. Widening both inputs preserves the ordered F64 accumulation.
func Dequantized(input, output []float32, m, n, k int,
	parallel func(int, int, func(int, int)), decode func([]float32, int)) bool {
	maxWidth := 8192
	// Wider panels repay the packing cost once several row tiles reuse them.
	if m >= 64 {
		maxWidth = 16384
	}
	// A partial tile pays for itself on large projections even before
	// the first full tile. Leave small expert matrices on their own path.
	short := available && m >= 4 && m < MinKQuantRows && n >= 128 &&
		k >= 128 && k <= maxWidth && (n > 2048 || k > 2048) && n*k >= 1<<20
	if n%columnTile != 0 || (!short && !eligible(m, n, k, maxWidth)) {
		return false
	}
	multiply(input, output, m, n, k, parallel, func(column int, panel []float64) {
		holder := dequantizedRows.Get().(*[]float32)
		defer dequantizedRows.Put(holder)
		if k%4 == 0 {
			// Offset neighboring source rows by 64 extra bytes to avoid
			// cache set conflicts at power-of-two feature widths.
			stride := k + 16
			if cap(*holder) < stride*columnTile {
				*holder = make([]float32, stride*columnTile)
			}
			rows := (*holder)[:stride*columnTile]
			for c := range columnTile {
				decode(rows[c*stride:][:k:k], column+c)
			}
			PackTransposeF32(&panel[0], &rows[0], columnTile, k, stride)
			return
		}
		if cap(*holder) < k {
			*holder = make([]float32, k)
		}
		row := (*holder)[:k]
		for c := range columnTile {
			decode(row, column+c)
			for feature, value := range row {
				panel[feature*columnTile+c] = float64(value)
			}
		}
	}, nil)
	// Let the portable path preserve the original NaN bits.
	for _, value := range output[:m*n] {
		if value != value {
			return false
		}
	}
	return true
}

var dequantizedRows = sync.Pool{New: func() any { return new([]float32) }}

// NarrowF64 stores one contiguous 16 by 8 or 16 by 16 tile. Input
// panels are feature-major and aligned to their row sizes, with 16
// activations and width weights per feature. k must be positive.
//
//go:noescape
func NarrowF64(activation, weights, output *float64, k, width int)
