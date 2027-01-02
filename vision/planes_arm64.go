//go:build !purego

package vision

func rgbaPlanes(src []byte, r, g, b []float32) int {
	n := len(r) &^ 15
	if n > 0 {
		rgba16(&src[0], &r[0], &g[0], &b[0], n)
	}
	return n
}

func nrgbaPlanes(src []byte, r, g, b []float32) int {
	n := len(r) &^ 15
	if n > 0 {
		nrgba16(&src[0], &r[0], &g[0], &b[0], n)
	}
	return n
}

func grayPlanes(src []byte, r, g, b []float32) int {
	n := len(r) &^ 15
	if n > 0 {
		gray16(&src[0], &r[0], &g[0], &b[0], n)
	}
	return n
}

func normalize32(dst, src []float32, m, d float32) {
	n := len(src) &^ 15
	if n > 0 {
		normalize16F32(&dst[0], &src[0], n, m, d)
	}
	normalizeScalar(dst[n:], src[n:], m, d)
}

func normalize64(dst, src []float64, m, d float64) {
	n := len(src) &^ 7
	if n > 0 {
		normalize8F64(&dst[0], &src[0], n, m, d)
	}
	normalizeScalar(dst[n:], src[n:], m, d)
}

//go:noescape
func rgba16(src *byte, r, green, b *float32, n int)

//go:noescape
func nrgba16(src *byte, r, green, b *float32, n int)

//go:noescape
func gray16(src *byte, r, green, b *float32, n int)

//go:noescape
func normalize16F32(dst, src *float32, n int, m, d float32)

//go:noescape
func normalize8F64(dst, src *float64, n int, m, d float64)

//go:noescape
func transpose32(dst, src *float32, width, stride int, m, d float32)

//go:noescape
func transpose64(dst, src *float64, width, stride int, m, d float64)

//go:noescape
func chroma16(y, cb, cr, rgb *byte, r, green, b *float32, n, step int)

func chromaPrefix(y, cb, cr []byte, step, offset int, rgb []byte, r, g, b []float32) int {
	n := len(y) &^ 15
	if n == 0 {
		return 0
	}
	_ = cb[n/step-1]
	_ = cr[n/step-1]
	if rgb != nil {
		chroma16(&y[0], &cb[0], &cr[0], &rgb[offset*3], nil, nil, nil, n, step)
	} else {
		chroma16(&y[0], &cb[0], &cr[0], nil, &r[offset], &g[offset], &b[offset], n, step)
	}
	return n
}
