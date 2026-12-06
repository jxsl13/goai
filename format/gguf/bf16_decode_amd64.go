package gguf

const nativeBF16DecodeColumns = 4

// directBF16F64Tile1 computes four dot products directly from canonical BF16 weights.
//
//go:noescape
func directBF16F64Tile1(x *float32, weights *byte, dst *float32, k int)

// directBF16F64Tile4x4 shares each weight conversion across four activation rows.
//
//go:noescape
func directBF16F64Tile4x4(x *float32, weights *byte, dst *float32, k, ldc int)

func nativeBF16MixedColumns(rows int) int {
	// Wider batches favor the portable loop in single-worker benchmarks.
	if rows > 8 {
		return 0
	}
	return nativeBF16DecodeColumns
}

func directBF16MixedTile(input []float32, weights []byte, output []float32, m, n, k, _ int) {
	row := 0
	for ; row+4 <= m; row += 4 {
		directBF16F64Tile4x4(&input[row*k], &weights[0], &output[row*n], k, n)
	}
	for ; row < m; row++ {
		directBF16F64Tile1(&input[row*k], &weights[0], &output[row*n], k)
	}
}

func bf16DecodePairNative(input []float32, weights []byte, output []float32) bool {
	return bf16DecodeMixedNative(input, weights, output, 2, len(output)/2, len(input)/2)
}

func bf16DecodeEightNative(input []float32, weights []byte, output []float32) bool {
	return bf16DecodeMixedNative(input, weights, output, 8, len(output)/8, len(input)/8)
}
