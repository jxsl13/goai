package nlp

func qwen35AttentionScores(scores, query, keys []float32, stride int, scale float32) {
	n := len(scores) &^ 3
	if n == 0 || len(query) < 32 || len(query)%4 != 0 {
		qwen35AttentionScoresScalar(scores, query, keys, stride, scale)
		return
	}
	qwen35AttentionScoresNeon(&scores[0], &query[0], &keys[0], n, len(query), stride, scale)
	if n < len(scores) {
		qwen35AttentionScoresScalar(scores[n:], query, keys[n*stride:], stride, scale)
	}
}

func qwen35AttentionValues(out, values, scores []float32, stride int, sum float32) {
	if len(scores) < 4 || len(out) < 32 || len(out)%16 != 0 {
		qwen35AttentionValuesScalar(out, values, scores, stride, sum)
		return
	}
	// The score scratch is dead after normalization. Division is rounded
	// as float32 before the same multiply-add used by the scalar path.
	for i := range scores {
		scores[i] /= sum
	}
	qwen35AttentionValuesNeon(&out[0], &values[0], &scores[0], len(scores), len(out), stride)
}

//go:noescape
func qwen35AttentionScoresNeon(scores, query, keys *float32, tokens, width, stride int, scale float32)

//go:noescape
func qwen35AttentionValuesNeon(out, values, weights *float32, tokens, width, stride int)
