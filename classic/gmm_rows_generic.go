//go:build !arm64 || purego

package classic

// The portable density loop handles the entire row range.
func (m *GaussianMixture) evaluateBlocks(x [][]float64, lo, hi int, logW []float64, sc *gmmScratch, finish func(int, []float64)) int {
	return lo
}
