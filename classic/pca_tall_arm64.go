//go:build !purego

package classic

const nativeGram4 = true

//go:noescape
func gram4Kernel(data, a, b, c, e *float64, stride, first, last int)

func accumulateGram4(data []float64, stride int, a, b, c, e []float64, first, last int) {
	gram4Kernel(&data[first*stride], &a[0], &b[0], &c[0], &e[0], stride, first, last)
}
