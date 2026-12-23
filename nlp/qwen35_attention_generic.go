//go:build !arm64

package nlp

func qwen35AttentionScores(scores, query, keys []float32, stride int, scale float32) {
	qwen35AttentionScoresScalar(scores, query, keys, stride, scale)
}

func qwen35AttentionValues(out, values, scores []float32, stride int, sum float32) {
	qwen35AttentionValuesScalar(out, values, scores, stride, sum)
}
