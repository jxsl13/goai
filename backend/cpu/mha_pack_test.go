package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestMHAPackHeadMatricesExact(t *testing.T) {
	// Cover partial row and column tiles, interleaved source heads, and
	// multiple destination views sharing a head stride as in backward.
	const rows, width, heads = 129, 19, 3
	const stride, span = heads * width, rows * width
	k, v := make([]float32, rows*stride), make([]float32, rows*stride)
	random := rand.New(rand.NewPCG(19, 129))
	for i := range k {
		k[i] = math.Float32frombits(random.Uint32())
		v[i] = math.Float32frombits(random.Uint32())
	}
	dst := make([]float32, heads*3*span)
	mhaPackHeadMatrices(rows, width, stride, heads,
		mhaHeadPack{src: k, dst: dst, headStride: 3 * span, transpose: true},
		mhaHeadPack{src: v, dst: dst[span:], headStride: 3 * span, transpose: true},
		mhaHeadPack{src: k, dst: dst[2*span:], headStride: 3 * span},
	)
	for head := range heads {
		for row := range rows {
			for col := range width {
				src := row*stride + head*width + col
				base := head * 3 * span
				transposed := base + col*rows + row
				rowMajor := base + 2*span + row*width + col
				if math.Float32bits(dst[transposed]) != math.Float32bits(k[src]) ||
					math.Float32bits(dst[span+transposed]) != math.Float32bits(v[src]) ||
					math.Float32bits(dst[rowMajor]) != math.Float32bits(k[src]) {
					t.Fatalf("packed value differs at head %d, row %d, column %d", head, row, col)
				}
			}
		}
	}
}
