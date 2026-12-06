//go:build arm64

package gguf

// dotQ6KNeon fuses the six-bit unpack, scale dequantization, and dot
// across a weight row. It accumulates each 256-weight block in F32 and
// combines the block subtotals in order in F64.
//
//go:noescape
func dotQ6KNeon(x *float32, raw, indexes *byte, blocks int) float64

func dotQ6_KRowASM(row []float32, raw []byte, k int) float64 {
	blocks := k / qkK
	if blocks == 0 {
		return 0
	}
	return dotQ6KNeon(&row[0], &raw[0], &qKByteToF32Indexes[0], blocks)
}

func init() { dotQ6KRowFn = dotQ6_KRowASM }

const q6kDotIsAsm = true
