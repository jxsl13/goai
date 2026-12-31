package strided

// TransposeF32 writes destination rows [lo,hi) of the transpose of a
// row-major rows × cols matrix into a separate row-major buffer.
func TransposeF32(dst, src []float32, rows, cols, lo, hi int) {
	const tile = 32
	for i := lo; i < hi; i += tile {
		end := min(hi, i+tile)
		for j := 0; j < rows; j += tile {
			limit := min(rows, j+tile)
			if end-i == tile && limit-j == tile && transposeTile(dst[i*rows+j:], src[j*cols+i:], rows, cols) {
				continue
			}
			for r := i; r < end; r++ {
				out := dst[r*rows+j : r*rows+limit]
				off := j*cols + r
				for k := range out {
					out[k] = src[off]
					off += cols
				}
			}
		}
	}
}
