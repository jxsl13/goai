package half

import "encoding/binary"

// WidenBF16LE decodes one little-endian BF16 word per destination value.
// The conversion preserves all bits, including signed zeros and NaN payloads.
func WidenBF16LE(dst []float32, src []byte) {
	if len(src)/2 < len(dst) {
		panic("half: short BF16 input")
	}
	i := widenBF16Prefix(dst, src)
	for ; i < len(dst); i++ {
		dst[i] = WidenBF16(binary.LittleEndian.Uint16(src[2*i:]))
	}
}

// WidenBF16Words converts native-endian BF16 words into the supplied FP32 buffer.
func WidenBF16Words(dst []float32, src []uint16) {
	dst = dst[:len(src)]
	i := widenBF16Prefix(dst, src)
	for ; i < len(src); i++ {
		dst[i] = WidenBF16(src[i])
	}
}
