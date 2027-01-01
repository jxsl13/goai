//go:build !purego && !race

package linalg

const absColumnParallelMin = 131072

// Accumulate whole groups of eight adjacent columns, leaving the tail to Go.
func nativeAbsColumns[T float32 | float64](data []T, sums []float64, n, stride int) int {
	width := len(sums) &^ 7
	if width == 0 || n == 0 {
		return 0
	}
	switch x := any(data).(type) {
	case []float64:
		absColumns64(&x[0], &sums[0], width, n, stride)
	case []float32:
		absColumns32(&x[0], &sums[0], width, n, stride)
	}
	return width
}

//go:noescape
func absColumns64(x, sums *float64, width, n, stride int)

//go:noescape
func absColumns32(x *float32, sums *float64, width, n, stride int)
