//go:build (goexperiment.simd && (arm64 || (amd64 && !bf16pack12))) || (arm64 && bf16resident)

package cpu

func encodeCheckpointBF16Pack12([]uint16, int, int) ([]byte, []int) {
	return nil, nil
}

func (*residentBF16Weight) matmulPackedSingle(_, _ []float32, _, _ int) bool {
	return false
}
