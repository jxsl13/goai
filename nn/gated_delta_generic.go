//go:build !arm64

package nn

func gatedDeltaStepVector(memory, dst, query, key, value []float32, decay, beta float32) int {
	return 0
}
