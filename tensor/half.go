package tensor

import "github.com/jxsl13/goai/internal/half"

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

func f32ToF16(f float32) uint16  { return half.NarrowF16(f) }
func f32ToBF16(f float32) uint16 { return half.NarrowBF16(f) }
