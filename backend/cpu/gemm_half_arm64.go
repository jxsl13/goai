package cpu

// Accumulate each feature block into the same registers in ascending
// order. The existing FP64 microkernel handles odd contraction lengths.
func halfProductBand(a, b, c []float64, m, k, n int) {
	if m%4 != 0 || n%8 != 0 || k < 4 {
		gemmF64Band(a, b, c, 0, m, k, n)
		return
	}
	for j := 0; j < n; j += 8 {
		for i := 0; i < m; i += 4 {
			gemmF64Tile4x8Neon(&a[i*k], &b[j], &c[i*n+j], k, k, n, n)
		}
	}
}
