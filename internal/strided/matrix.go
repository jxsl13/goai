// Package strided gathers matrix views into dense row-major storage.
package strided

// GatherMatrix copies a strided rectangle into dst in row-major order.
// A plain Go conversion is applied per element. A uint16 source and
// destination can therefore be used to copy unchanged half-float bits.
func GatherMatrix[S, D ~float32 | ~float64 | ~uint16](dst []D, src []S, rows, cols, s0, s1, off int) {
	const blk = 16
	for i0 := 0; i0 < rows; i0 += blk {
		iMax := min(i0+blk, rows)
		for j0 := 0; j0 < cols; j0 += blk {
			jMax := min(j0+blk, cols)
			for i := i0; i < iMax; i++ {
				d := dst[i*cols+j0 : i*cols+jMax]
				s := off + i*s0 + j0*s1
				for p := range d { // increment the source offset (no per-element multiply)
					d[p] = D(src[s])
					s += s1
				}
			}
		}
	}
}
