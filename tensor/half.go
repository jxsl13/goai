package tensor

import (
	"math"

	"github.com/jxsl13/goai/internal/half"
)

// 16-bit float conversions (§T27). f16 = IEEE-754 binary16 (1/5/10). bf16 =
// 1/8/7, the top 16 bits of a float32. Both f32→16 use round-to-nearest-even to
// match numpy (f16) and torch (bf16). Confirmed vs those references (§R41).

// RoundToHalfF32 rounds each src float32 to the 16-bit float dtype dt (F16/BF16) and back
// to float32, writing into dst (len(dst) must be ≥ len(src)). It is bit-identical to
// casting a contiguous F32 tensor to dt and back to F32, but in a SINGLE pass with no
// intermediate tensor — the AMP master→compute sync fused this from two Casts (two
// allocations + two passes + a copy) down to one. A non-half dt is a plain copy.
func RoundToHalfF32(dst, src []float32, dt Dtype) {
	// One slice check at entry instead of a bounds check per stored element. The loops range over
	// src and index dst, which the compiler cannot prove is long enough — the documented
	// len(dst) >= len(src) precondition is not something it can see. Reslicing states it once.
	//
	// The only behavior change is that a too-short dst — already a programming error by the doc
	// above — now panics here rather than partway through the loop.
	dst = dst[:len(src)]
	switch dt {
	case F16:
		for i, v := range src {
			dst[i] = half.WidenF16(f32ToF16(v))
		}
	case BF16:
		for i, v := range src {
			dst[i] = half.WidenBF16(f32ToBF16(v))
		}
	default:
		copy(dst, src)
	}
}

// f32ToF16 converts float32 to IEEE binary16 bits with round-to-nearest-even.
func f32ToF16(f float32) uint16 {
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

// f32ToBF16 converts float32 to bfloat16 bits with round-to-nearest-even.
func f32ToBF16(f float32) uint16 {
	b := math.Float32bits(f)
	if b&0x7FFFFFFF > 0x7F800000 { // NaN → keep NaN (set a mantissa bit)
		return uint16(b>>16) | 0x0040
	}
	rounding := ((b >> 16) & 1) + 0x7FFF
	return uint16((b + rounding) >> 16)
}
