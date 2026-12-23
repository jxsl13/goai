package nlp

func qwen35AttentionScoresScalar(scores, query, keys []float32, stride int, scale float32) {
	for token := range scores {
		key := keys[token*stride:][:len(query)]
		var dot float32
		for i, q := range query {
			dot += q * key[i]
		}
		scores[token] = dot * scale
	}
}

func qwen35AttentionValuesScalar(out, values, scores []float32, stride int, sum float32) {
	for token, score := range scores {
		weight := score / sum
		value := values[token*stride:][:len(out)]
		for i, v := range value {
			out[i] += weight * v
		}
	}
}
