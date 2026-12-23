package gguf

import "github.com/jxsl13/goai/internal/bf16amx"

//go:noescape
func quantShort4x4(input *float64, weights, output *float32, k int)

// The ordinary one-row dot and the existing 16-row batch path handle the
// sizes either side of the measured short expert projections.
func quantDecodeShort(qt QuantType, input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	if m < 2 || m >= 16 || !bf16amx.Available() {
		return false
	}
	if k < 512 || k > 2048 || k%2 != 0 || n < 512 || n > 2048 || n%4 != 0 {
		return false
	}
	switch qt {
	case Q4_K, Q5_K, Q5_0, Q8_0:
		return shortProjectionRows(input, output, m, n, k, decode)
	}
	return false
}

// Pack only the activations. Each decoded weight row stays contiguous and
// serves four token rows at a time, retaining an ascending feature reduction.
func shortProjectionRows(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	holder := quantF64Tiler.inputs.Get().(*[]float64)
	defer quantF64Tiler.inputs.Put(holder)
	size := (m + 3) / 4 * 4 * k
	if cap(*holder) < size {
		*holder = make([]float64, size)
	}
	x := (*holder)[:size]
	packNativeQuantInput(x, input, m, k, 4)
	qmatmulParallelChunksAligned(n, m*k, 4, func(lo, hi int) {
		buf, handle := borrowQuantScratch(4 * k)
		defer releaseQuantScratch(handle)
		var tile [16]float32
		for col := lo; col < hi; col += 4 {
			for c := range 4 {
				decode(buf[c*k:][:k], col+c)
			}
			for row := 0; row < m; row += 4 {
				quantShort4x4(&x[row*k], &buf[0], &tile[0], k)
				for r := 0; r < min(4, m-row); r++ {
					dst := output[(row+r)*n+col:][:4]
					dst[0], dst[1], dst[2], dst[3] = tile[r], tile[4+r], tile[8+r], tile[12+r]
				}
			}
		}
	})
	// Use the original scalar path for exceptional NaN payload selection,
	// as in the other exact native tiles.
	for _, v := range output {
		if v != v {
			return false
		}
	}
	return true
}
