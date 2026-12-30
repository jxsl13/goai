package strided

//go:noescape
func transpose32x32(dst, src *float32, dstStride, srcStride int)

func transposeTile(dst, src []float32, ds, ss int) bool {
	_ = dst[31*ds+31]
	_ = src[31*ss+31]
	transpose32x32(&dst[0], &src[0], ds, ss)
	return true
}
