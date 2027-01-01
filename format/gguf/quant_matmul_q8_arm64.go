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

//go:noescape
func dotQ8PairsNeon(x *float32, raw *byte, out *float32, scales *float32, indexes *byte, blocks, rowBytes, pairs int)

func q8FusedDecodeM1Neon(row []float32, weight []byte, n, k, rowBytes int, outf []float32) {
	blocks := k / blockElems
	if blocks == 0 {
		return
	}
	scales, indexes := half.F16TableBase(), &qKByteToF32Indexes[0]
	column := 0
	// Pairing amortizes activation loads on short rows. Wider rows stream
	// better as independent dots when several chunks are active.
	if k <= 512 && n >= 2 {
		pairs := n / 2
		dotQ8PairsNeon(&row[0], &weight[0], &outf[0], scales, indexes, blocks, rowBytes, pairs)
		column = 2 * pairs
	}
	for ; column < n; column++ {
		outf[column] = dotQ8RowNeon(&row[0], &weight[column*rowBytes], scales, indexes, blocks)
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

// dotQ8TileExactNeon computes two output columns for two feature-interleaved
// input rows. Returns the two inputs' results for each weight row in turn.
//
//go:noescape
func dotQ8TileExactNeon(x *float64, raw0, raw1 *byte, f16 *float32, indexes *byte, blocks int) (a, b, c, d float32)

func q8TwoInputsNeon(input []float32, weight []byte, output []float32, n, k, rowBytes int) bool {
	if !nativeLittleEndian || n < 2 || len(input) > 1<<19 {
		return false
	}
	holder := quantF64Tiler.inputs.Get().(*[]float64)
	defer quantF64Tiler.inputs.Put(holder)
	if cap(*holder) < len(input) {
		*holder = make([]float64, len(input))
	}
	packed := (*holder)[:len(input)]
	first, second := input[:k], input[k:]
	for i, value := range first {
		packed[2*i], packed[2*i+1] = float64(value), float64(second[i])
	}

	blocks := k / blockElems
	scales, indexes := half.F16TableBase(), &qKByteToF32Indexes[0]
	qmatmulParallelChunksAligned(n, 2*k, 2, func(lo, hi int) {
		for column := lo; column < hi; column += 2 {
			next := min(column+1, hi-1)
			a, b, c, d := dotQ8TileExactNeon(&packed[0], &weight[column*rowBytes], &weight[next*rowBytes], scales, indexes, blocks)
			output[column], output[n+column] = a, b
			output[next], output[n+next] = c, d
		}
	})
	for _, v := range output {
		if v != v {
			// The scalar path defines which NaN payload survives.
			return false
		}
	}
	return true
}

func init() {
	q8FusedDecodeM1 = q8FusedDecodeM1Neon
	dequantQ8Into0 = dequantQ8IntoNeon
	q8TwoInputsNative = q8TwoInputsNeon
	dequantQ50Native = dequantQ50IntoNeon
	orderedEightNative = orderedEightNeon
	dequantQ40Native = dequantQ40IntoNeon
}

// For each 16-code half, duplicate the two bytes of the fifth-bit plane
// and select one bit per lane.
var q50Masks = [48]byte{
	0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
	2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
	1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
}

//go:noescape
func dequantQ50BlocksNeon(dst *float32, raw *byte, scales *float32, indexes, masks *byte, blocks int)

func dequantQ50IntoNeon(dst []float32, raw []byte) {
	dequantQ50BlocksNeon(&dst[0], &raw[0], half.F16TableBase(), &qKByteToF32Indexes[0], &q50Masks[0], len(dst)/blockElems)
}

//go:noescape
func orderedEightNeon(x, w, out *float32, k int)

//go:noescape
func dequantQ40BlocksNeon(dst *float32, raw *byte, scales *float32, indexes *byte, blocks int)

func dequantQ40IntoNeon(dst []float32, raw []byte) {
	dequantQ40BlocksNeon(&dst[0], &raw[0], half.F16TableBase(), &qKByteToF32Indexes[0], len(dst)/blockElems)
}

// q50ShortNeon expands each block once for two to four activation rows.
// The three-row case duplicates the first row in the unused fourth lane.
//
//go:noescape
func q50ShortNeon(x *float32, raw *byte, scales *float32, indexes, masks *byte, blocks, m int, dst *float32)
