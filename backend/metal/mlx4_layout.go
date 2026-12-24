//go:build darwin && cgo

package metal

// mlx4RowLayout reorders MLX4 rows for the Metal kernels. A gguf.MLX4 row
// holds K/64 groups of a bfloat16 scale, a bfloat16 bias and 32 code bytes.
// On Metal each row holds its K/2 code bytes first and then the
// (scale, bias) pairs, so the codes load as aligned 8-byte words and both
// parameters of a group as one 4-byte word. Rows keep their size and stay
// self-contained, so row views and expert offsets into a buffer are the same
// in both layouts. src must hold whole rows of k inputs; k is a multiple of 64.
func mlx4RowLayout(src []byte, k int) []byte {
	groups := k / 64
	rowBytes := groups * 36
	dst := make([]byte, len(src))
	for row := 0; row+rowBytes <= len(src); row += rowBytes {
		in, out := src[row:row+rowBytes], dst[row:row+rowBytes]
		params := out[groups*32:]
		for g := range groups {
			block := in[g*36 : g*36+36]
			copy(out[g*32:g*32+32], block[4:])
			copy(params[g*4:g*4+4], block[:4])
		}
	}
	return dst
}
