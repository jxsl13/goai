//go:build !arm64

package nlp

func qwen35DeltaHead(state, out, query, key, value []float32, decay, beta, scale float32) {
	qwen35DeltaHeadScalar(state, out, query, key, value, decay, beta, scale)
}
