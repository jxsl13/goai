package routerloss

//go:noescape
func fold16(dst, src *float64, width, rows int)

func foldWide(dst, src []float64) bool {
	if len(dst)%16 != 0 || len(src) == 0 {
		return false
	}
	// Keep the strided column passes inside a cache-sized token block.
	stride := len(dst)
	for len(src) > 0 {
		n := min(len(src)/stride, 128)
		fold16(&dst[0], &src[0], stride, n)
		src = src[n*stride:]
	}
	return true
}
