package simd

// ScaleRowF32 writes a feature-wise product with FP64 intermediates.
// IA3 uses this for both its forward output and activation cotangent.
func ScaleRowF32(dst, x, scale []float32) {
	dst, scale = dst[:len(x)], scale[:len(x)]
	for j := scaleRowPrefix(dst, x, scale); j < len(x); j++ {
		dst[j] = float32(float64(x[j]) * float64(scale[j]))
	}
}

// AccumulateRowF32 adds one row's products into independent FP64
// feature sums. Call in ascending row order to preserve rounding.
func AccumulateRowF32(sums []float64, g, x []float32) {
	sums, x = sums[:len(g)], x[:len(g)]
	for j := accumulateRowPrefix(sums, g, x); j < len(g); j++ {
		sums[j] += float64(g[j]) * float64(x[j])
	}
}
