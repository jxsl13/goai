//go:build !arm64 || purego

package classic

const nativeGram4 = false

func accumulateGram4(data []float64, stride int, a, b, c, e []float64, first, last int) {
	for i := first; i < last; i++ {
		dst := data[i*stride : i*stride+i+1]
		v0, v1, v2, v3 := a[i], b[i], c[i], e[i]
		for j, v := range dst {
			v += v0 * a[j]
			v += v1 * b[j]
			v += v2 * c[j]
			dst[j] = v + v3*e[j]
		}
	}
}
