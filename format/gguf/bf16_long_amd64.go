package gguf

// bf16DecodeLongAVX bounds widened activation scratch by processing long
// prompts in blocks. Each row keeps the existing exact F64 feature order.
func bf16DecodeLongAVX(input []float32, weights []byte, output []float32, m, n, k int) bool {
	const blockRows, minTailRows = 256, 16
	if m <= blockRows || (!rawBF16GatherAvailable && !rawBF16AVX2Available) {
		return false
	}
	for first := 0; first < m; {
		rows := min(blockRows, m-first)
		if tail := m - first - rows; tail > 0 && tail < minTailRows {
			rows -= minTailRows
		}
		x := input[first*k : (first+rows)*k]
		y := output[first*n : (first+rows)*n]
		if !bf16DecodePackedAVX512(x, weights, y, rows, n, k) &&
			!bf16DecodeGatherBatch(x, weights, y, rows, n, k) &&
			!bf16DecodeAVX2(x, weights, y, rows) {
			return false
		}
		first += rows
	}
	return true
}
