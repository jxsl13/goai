package nn

//go:noescape
func decodeNF4NEON(dst *float32, packed *byte, scales, codes *float64, blocks int)

// The caller partitions complete 64-value blocks into nonempty ranges.
func decodeNF4BlocksF32(dst []float32, packed []byte, scales []float64) bool {
	decodeNF4NEON(&dst[0], &packed[0], &scales[0], &nf4Codes[0], len(scales))
	return true
}
