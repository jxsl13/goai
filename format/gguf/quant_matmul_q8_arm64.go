//go:build arm64

package gguf

import "github.com/jxsl13/goai/internal/half"

// dotQ8RowNeon fuses an entire Q8_0 row's signed-int8 widening, per-block
// f16 scale application, and activation dot. Keeping the block loop in
// assembly amortizes the Go/assembly boundary over the full output row.
// Accumulation is f32-vectorized, so this path is tolerance-gated rather than
// bit-identical to the portable f64-per-element reference.
//
//go:noescape
func dotQ8RowNeon(x *float32, raw *byte, f16 *float32, indexes *byte, blocks int) float32

func q8FusedDecodeM1Neon(row []float32, weight []byte, n, k, rowBytes int, outf []float32) {
	blocks := k / blockElems
	if blocks == 0 {
		return
	}
	for ni := range n {
		outf[ni] = dotQ8RowNeon(
			&row[0], &weight[ni*rowBytes], half.F16TableBase(), &qKByteToF32Indexes[0], blocks,
		)
	}
}

//go:noescape
func dequantQ8BlocksNeon(dst *float32, raw *byte, scales *float32, indexes *byte, blocks int)

func dequantQ8IntoNeon(dst []float32, raw []byte) {
	if len(dst) == 0 {
		return
	}
	blocks := len(dst) / blockElems
	if len(dst)%blockElems != 0 || blocks > len(raw)/34 {
		panic("gguf: incomplete Q8_0 block")
	}
	dequantQ8BlocksNeon(&dst[0], &raw[0], half.F16TableBase(), &qKByteToF32Indexes[0], blocks)
}

func init() {
	q8FusedDecodeM1 = q8FusedDecodeM1Neon
	dequantQ8Into0 = dequantQ8IntoNeon
}
