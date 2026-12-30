// Package half converts binary16 and bfloat16 storage values.
package half

import (
	"encoding/binary"
	"math"
)

// f16LUT contains the exact FP32 value for every binary16 bit pattern.
var f16LUT [1 << 16]float32

func init() {
	for h := range f16LUT {
		f16LUT[h] = f16ToF32Bits(uint16(h))
	}
}

// F16TableBase returns the first of 65536 read-only entries for native kernels.
func F16TableBase() *float32 { return &f16LUT[0] }

// WidenF16 widens an IEEE-754 half to f32 via the precomputed table (bit-identical to
// f16ToF32Bits, which built it).
func WidenF16(h uint16) float32 { return f16LUT[h] }

// f16ToF32Bits is the direct bit-manipulation widening; f16LUT is built from it, and it
// is the reference the table reproduces exactly.
func f16ToF32Bits(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1F
	frac := uint32(h) & 0x3FF
	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		e := uint32(127 - 15 + 1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3FF
		return math.Float32frombits(sign | e<<23 | frac<<13)
	case 0x1F:
		return math.Float32frombits(sign | 0xFF<<23 | frac<<13)
	default:
		return math.Float32frombits(sign | (exp+127-15)<<23 | frac<<13)
	}
}

// WidenBF16 converts bfloat16 bits to float32 (a pure left shift).
func WidenBF16(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// WidenF16LE decodes one little-endian binary16 word per destination value.
func WidenF16LE(dst []float32, src []byte) {
	if len(src)/2 < len(dst) {
		panic("half: short F16 input")
	}
	i := widenF16Prefix(dst, src)
	for ; i < len(dst); i++ {
		dst[i] = WidenF16(binary.LittleEndian.Uint16(src[2*i:]))
	}
}

// WidenF16Words converts binary16 storage words, preserving all NaN payload bits.
func WidenF16Words(dst []float32, src []uint16) {
	dst = dst[:len(src)]
	i := widenF16Prefix(dst, src)
	for ; i < len(src); i++ {
		dst[i] = WidenF16(src[i])
	}
}

// WidenMatrix writes a strided matrix of half values into FP32 output rows.
// As in tensor.Cast, dense input preserves NaN bits; strided input converts
// through float64, including its treatment of signaling NaNs.
func WidenMatrix(dst []float32, src []uint16, rows, cols, dstStride, s0, s1, off int, bfloat bool) {
	if rows == 0 || cols == 0 {
		return
	}
	if s1 == 1 && s0 == cols {
		for i := range rows {
			d := dst[i*dstStride:][:cols]
			s := src[off+i*s0:][:cols]
			if bfloat {
				WidenBF16Words(d, s)
			} else {
				WidenF16Words(d, s)
			}
		}
		return
	}
	const tile = 16
	for i0 := 0; i0 < rows; i0 += tile {
		for j0 := 0; j0 < cols; j0 += tile {
			for i := i0; i < min(i0+tile, rows); i++ {
				d := dst[i*dstStride+j0:][:min(tile, cols-j0)]
				k := off + i*s0 + j0*s1
				if bfloat {
					for j := range d {
						d[j] = float32(float64(WidenBF16(src[k])))
						k += s1
					}
				} else {
					for j := range d {
						d[j] = float32(float64(WidenF16(src[k])))
						k += s1
					}
				}
			}
		}
	}
}
