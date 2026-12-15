package nlp

// For widths divisible by eight, state packs eight adjacent value
// channels for each key feature. The lanes then accumulate distinct
// value channels in scalar feature order, without a horizontal sum.
func qwen35DeltaHead(state, out, query, key, value []float32, decay, beta, scale float32) {
	width := len(key)
	if width == 0 || width%8 != 0 {
		qwen35DeltaHeadScalar(state, out, query, key, value, decay, beta, scale)
		return
	}
	if width%16 == 0 {
		qwen35DeltaHeadPairNeon(&state[0], &out[0], &query[0], &key[0], &value[0], width, decay, beta, scale)
		return
	}
	qwen35DeltaHeadNeon(&state[0], &out[0], &query[0], &key[0], &value[0], width, decay, beta, scale)
}

//go:noescape
func qwen35DeltaHeadNeon(state, out, query, key, value *float32, width int, decay, beta, scale float32)

//go:noescape
func qwen35DeltaHeadPairNeon(state, out, query, key, value *float32, width int, decay, beta, scale float32)
