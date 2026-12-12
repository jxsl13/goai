package nlp

func qwen35DeltaHeadScalar(state, out, query, key, value []float32, decay, beta, scale float32) {
	width := len(key)
	for i := range state {
		state[i] *= decay
	}
	for j, v := range value {
		row := state[j*width:][:width]
		var prediction float32
		for i, k := range key {
			prediction += row[i] * k
		}
		delta := (v - prediction) * beta
		var dot float32
		for i, k := range key {
			row[i] += k * delta
			dot += row[i] * query[i]
		}
		out[j] = dot * scale
	}
}
