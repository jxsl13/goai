package half

import "math"

// NarrowF16 converts float32 to IEEE binary16 bits with round-to-nearest-even.
func NarrowF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xFF
	mant := b & 0x007FFFFF

	if exp == 0xFF { // Inf / NaN
		if mant != 0 {
			return sign | 0x7E00 // quiet NaN
		}
		return sign | 0x7C00 // Inf
	}
	e := exp - 127 + 15 // rebias to f16
	if e >= 0x1F {
		return sign | 0x7C00 // overflow → Inf
	}
	if e <= 0 { // subnormal or zero
		if e < -10 {
			return sign // underflow → ±0
		}
		mant |= 0x00800000 // implicit leading 1
		shift := uint32(14 - e)
		lower := mant & ((1 << shift) - 1)
		half := uint32(1) << (shift - 1)
		res := mant >> shift
		if lower > half || (lower == half && res&1 == 1) {
			res++
		}
		return sign | uint16(res)
	}
	// Branchless round-to-nearest-even: fold the round bias (0xFFF) and the
	// tie-to-even term ((mant>>13)&1) into one add before the >>13, so the
	// data-dependent ~50/50 rounding branch disappears. The mantissa→exponent
	// carry (0x7BFF→0x7C00 = Inf) falls out of the same add. Bit-identical to the
	// branchy RNE: (mant+0xFFF+((mant>>13)&1))>>13 == (mant>>13)+roundup ∀ cases.
	res := uint16(e<<10) + uint16((mant+0x0FFF+((mant>>13)&1))>>13)
	return sign | res
}

// NarrowBF16 converts float32 to bfloat16 bits with round-to-nearest-even.
func NarrowBF16(f float32) uint16 {
	b := math.Float32bits(f)
	if b&0x7FFFFFFF > 0x7F800000 { // NaN → keep NaN (set a mantissa bit)
		return uint16(b>>16) | 0x0040
	}
	rounding := ((b >> 16) & 1) + 0x7FFF
	return uint16((b + rounding) >> 16)
}

// NarrowF16Words writes IEEE binary16 storage words with ties rounded to even.
func NarrowF16Words(dst []uint16, src []float32) {
	dst = dst[:len(src)]
	for i := narrowF16Prefix(dst, src); i < len(src); i++ {
		dst[i] = NarrowF16(src[i])
	}
}

// NarrowBF16Words writes bfloat16 storage words with ties rounded to even.
func NarrowBF16Words(dst []uint16, src []float32) {
	dst = dst[:len(src)]
	for i := narrowBF16Prefix(dst, src); i < len(src); i++ {
		dst[i] = NarrowBF16(src[i])
	}
}
