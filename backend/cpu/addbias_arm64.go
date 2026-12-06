//go:build goexperiment.simd

package cpu

func addBiasVec(a, b decodeVec) decodeVec { return decodeVec{a.lo.Add(b.lo), a.hi.Add(b.hi)} }

// Keep each lane's float64 sum in registers. Every column still adds rows in
// order and narrows only at the final store.
func addBiasBackwardF32Native(dst, src []float32, rows, cols, lo, hi int) bool {
	if hi-lo < 8 {
		return false
	}
	j := lo
	for ; j+15 < hi; j += 16 {
		var a, b, c, d decodeVec
		for i := 0; i < rows; i++ {
			row := src[i*cols+j:][:16]
			a = addBiasVec(a, decodeLoadF32(row))
			b = addBiasVec(b, decodeLoadF32(row[4:]))
			c = addBiasVec(c, decodeLoadF32(row[8:]))
			d = addBiasVec(d, decodeLoadF32(row[12:]))
		}
		a.store(dst[j:])
		b.store(dst[j+4:])
		c.store(dst[j+8:])
		d.store(dst[j+12:])
	}
	for ; j+7 < hi; j += 8 {
		var a, b decodeVec
		for i := 0; i < rows; i++ {
			row := src[i*cols+j:][:8]
			a = addBiasVec(a, decodeLoadF32(row))
			b = addBiasVec(b, decodeLoadF32(row[4:]))
		}
		a.store(dst[j:])
		b.store(dst[j+4:])
	}
	for ; j < hi; j++ {
		var sum float64
		for i := 0; i < rows; i++ {
			sum += float64(src[i*cols+j])
		}
		dst[j] = float32(sum)
	}
	return true
}
