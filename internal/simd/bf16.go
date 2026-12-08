package simd

import (
	"encoding/binary"
	"math"
)

// WidenBF16LE decodes one little-endian BF16 word per destination value.
// The conversion preserves all bits, including signed zeros and NaN payloads.
func WidenBF16LE(dst []float32, src []byte) {
	if len(src)/2 < len(dst) {
		panic("simd: short BF16 input")
	}
	i := widenBF16Prefix(dst, src)
	for ; i < len(dst); i++ {
		dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(src[2*i:])) << 16)
	}
}
