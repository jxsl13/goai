//go:build goexperiment.simd

package bf16amx

import (
	"math"
	"simd/archsimd"
	"sync"
	"unsafe"
)

const tileF32 = 32

// TileF32 multiplies feature-major 32-row and 32-column panels. Each panel
// must be aligned to 256 bytes. k must be positive.
//
//go:noescape
func TileF32(apack, bpack, c *float32, k, ldc int)

func alignF32(values []float32, n int) []float32 {
	address := uintptr(unsafe.Pointer(&values[0]))
	offset := int(-address&255) / 4
	return values[offset:][:n]
}

type dequantizedF32Scratch struct {
	weights []float32
	results [tileF32 * tileF32]float32
	wide    [tileF32 * tileF32]float64
}

func (work *dequantizedF32Scratch) multiplyWide(a, b []float32, out []float32, k, stride, rows int) {
	// Limit the length of each F32 reduction, then sum its partials in F64.
	const segment = 512
	clear(work.wide[:])
	for start := 0; start < k; start += segment {
		offset := start * tileF32
		TileF32(&a[offset], &b[offset], &work.results[0], min(segment, k-start), tileF32)
		for i, value := range work.results {
			work.wide[i] += float64(value)
		}
	}
	for row := range rows {
		to := out[row*stride:][:tileF32]
		from := work.wide[row*tileF32:][:tileF32]
		for i, value := range from {
			to[i] = float32(value)
		}
	}
}

var dequantizedF32Pool = sync.Pool{New: func() any { return new(dequantizedF32Scratch) }}
var dequantizedF32ActivationPool = sync.Pool{New: func() any { return new([]float32) }}

// DequantizedF32 runs K-quant products with F32 accumulation and bounded
// scratch. Exceptional values use the caller's existing fallback.
func DequantizedF32(input, output []float32, m, n, k int,
	parallel func(int, int, func(int, int)), decode func([]float32, int)) bool {
	const maxWidth = 16384
	if n%tileF32 != 0 || !eligible(m, n, k, maxWidth) {
		return false
	}
	const maxElements = 2 << 20 // 8 MiB packed activation budget
	// Each row window repacks every weight panel. Use the activation budget
	// to keep more tiles together for long prompts.
	blockRows := maxElements / k / tileF32 * tileF32
	padded := (min(m, blockRows) + tileF32 - 1) / tileF32 * tileF32
	elements := padded * k
	var local []float32
	activation := &local
	// Most expert batches fit in a small reusable panel. Large prompts can
	// use the full packing budget without leaving that allocation in the pool.
	const activationPoolLimit = 1 << 19 // 2 MiB before alignment
	if elements <= activationPoolLimit {
		activation = dequantizedF32ActivationPool.Get().(*[]float32)
		defer dequantizedF32ActivationPool.Put(activation)
	}
	if cap(*activation) < elements+63 {
		*activation = make([]float32, elements+63)
	}
	a := alignF32((*activation)[:elements+63], elements)
	for first := 0; first < m; first += blockRows {
		rows := min(blockRows, m-first)
		last := rows / tileF32 * tileF32
		if last < rows {
			clear(a[last*k:][:tileF32*k])
		}
		x := input[first*k:]
		for row := 0; row < rows; row += tileF32 {
			PackF32Panel(a[row*k:], x[row*k:], k, k, min(tileF32, rows-row))
		}

		y := output[first*n:]
		parallel(n/tileF32, rows*k*tileF32, func(lo, hi int) {
			work := dequantizedF32Pool.Get().(*dequantizedF32Scratch)
			defer dequantizedF32Pool.Put(work)
			need := k*tileF32 + 63
			if cap(work.weights) < need {
				work.weights = make([]float32, need)
			}
			panel := alignF32(work.weights[:need], k*tileF32)
			holder := dequantizedRows.Get().(*[]float32)
			defer dequantizedRows.Put(holder)
			const packedRows = 4
			if cap(*holder) < packedRows*k {
				*holder = make([]float32, packedRows*k)
			}
			weights := (*holder)[:packedRows*k]
			for p := lo; p < hi; p++ {
				column := p * tileF32
				for c := 0; c < tileF32; c += packedRows {
					for r := range packedRows {
						decode(weights[r*k:][:k], column+c+r)
					}
					PackF32Panel(panel[c:], weights, k, k, packedRows)
				}
				if k > 8192 {
					for row := 0; row < rows; row += tileF32 {
						work.multiplyWide(a[row*k:], panel, y[row*n+column:], k, n, min(tileF32, rows-row))
					}
					continue
				}
				for row := 0; row < last; row += tileF32 {
					TileF32(&a[row*k], &panel[0], &y[row*n+column], k, n)
				}
				if last < rows {
					TileF32(&a[last*k], &panel[0], &work.results[0], k, tileF32)
					for r := range rows - last {
						copy(y[(last+r)*n+column:][:tileF32], work.results[r*tileF32:][:tileF32])
					}
				}
			}
		})
	}
	for _, value := range output[:m*n] {
		if value != value || math.IsInf(float64(value), 0) {
			return false
		}
	}
	return true
}

// PackF32Panel transposes rows into a feature-major, 32-lane panel.
// The feature count k must be a multiple of four.
func PackF32Panel(dst, weights []float32, k, stride, rows int) {
	const width = 32
	fullRows := rows &^ 3
	for col := 0; col < fullRows; col += 4 {
		w0, w1 := weights[col*stride:][:k], weights[(col+1)*stride:][:k]
		w2, w3 := weights[(col+2)*stride:][:k], weights[(col+3)*stride:][:k]
		for p := 0; p < k; p += 4 {
			a, b := archsimd.LoadFloat32x4(w0[p:]).ToBits(), archsimd.LoadFloat32x4(w1[p:]).ToBits()
			c, d := archsimd.LoadFloat32x4(w2[p:]).ToBits(), archsimd.LoadFloat32x4(w3[p:]).ToBits()
			lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
			hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
			tile := dst[p*width+col:]
			lo0.InterleaveLo(lo1).BitsToFloat32().Store(tile)
			lo0.InterleaveHi(lo1).BitsToFloat32().Store(tile[width:])
			hi0.InterleaveLo(hi1).BitsToFloat32().Store(tile[2*width:])
			hi0.InterleaveHi(hi1).BitsToFloat32().Store(tile[3*width:])
		}
	}
	for col := fullRows; col < rows; col++ {
		for feature, value := range weights[col*stride:][:k] {
			dst[feature*width+col] = value
		}
	}
}
