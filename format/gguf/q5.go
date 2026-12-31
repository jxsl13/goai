package gguf

import (
	"encoding/binary"
	"math"

	"github.com/jxsl13/goai/internal/half"
)

const (
	q50BlockSize = 22
	q51BlockSize = 24
)

// Each block stores the low four bits in the nibble plane and the fifth
// bit in a separate little-endian word. The first nibble of each byte
// belongs to the first half of the 32-value block.
func dequantQ5Into(dst []float32, raw []byte, affine bool) {
	size, header := q50BlockSize, 2
	if affine {
		size, header = q51BlockSize, 4
	}
	for b := range len(dst) / blockElems {
		blk := raw[b*size:][:size]
		d := half.WidenF16(binary.LittleEndian.Uint16(blk))
		var minimum float32
		bias := 16
		if affine {
			minimum = half.WidenF16(binary.LittleEndian.Uint16(blk[2:]))
			bias = 0
		}
		high := binary.LittleEndian.Uint32(blk[header:])
		y := dst[b*blockElems:][:blockElems]
		for i, packed := range blk[header+4:] {
			lo := int(packed&15) | int((high>>i)&1)<<4
			hi := int(packed>>4) | int((high>>(i+blockElems/2))&1)<<4
			a, z := d*float32(lo-bias), d*float32(hi-bias)
			if affine {
				a += minimum
				z += minimum
			}
			y[i], y[i+blockElems/2] = a, z
		}
	}
}

var (
	dequantQ50Native func([]float32, []byte)
	q50EightNative   func(x, w, out *float32, k int)
)

func dequantQ5_0Into(dst []float32, raw []byte) {
	if dequantQ50Native != nil && len(dst) >= blockElems && len(dst)/blockElems <= len(raw)/q50BlockSize {
		dequantQ50Native(dst, raw)
		return
	}
	dequantQ5Into(dst, raw, false)
}

func dequantQ5_1Into(dst []float32, raw []byte) { dequantQ5Into(dst, raw, true) }

func quantizeQ5(x []float32, affine bool) []byte {
	size, header := q50BlockSize, 2
	if affine {
		size, header = q51BlockSize, 4
	}
	out := make([]byte, len(x)/blockElems*size)
	for b := range len(x) / blockElems {
		values := x[b*blockElems:][:blockElems]
		blk := out[b*size:][:size]
		var scale, minimum float32
		rounding := float32(16.5)
		if affine {
			low, high := float32(math.MaxFloat32), -float32(math.MaxFloat32)
			for _, value := range values {
				if value < low {
					low = value
				}
				if value > high {
					high = value
				}
			}
			minimum, scale, rounding = low, (high-low)/31, 0.5
			binary.LittleEndian.PutUint16(blk[2:], f32ToF16(minimum))
		} else {
			var signedMax, magnitude float32
			for _, value := range values {
				if abs := float32(math.Abs(float64(value))); abs > magnitude {
					magnitude, signedMax = abs, value
				}
			}
			scale = signedMax / -16
		}
		binary.LittleEndian.PutUint16(blk, f32ToF16(scale))
		var inverse float32
		if scale != 0 {
			inverse = 1 / scale
		}
		var high uint32
		for i := range blockElems / 2 {
			lo := q5Code((values[i]-minimum)*inverse + rounding)
			hi := q5Code((values[i+blockElems/2]-minimum)*inverse + rounding)
			blk[header+4+i] = (lo & 15) | (hi&15)<<4
			high |= uint32(lo>>4)<<i | uint32(hi>>4)<<(i+blockElems/2)
		}
		binary.LittleEndian.PutUint32(blk[header:], high)
	}
	return out
}

func q5Code(value float32) byte {
	if !(value > 0) {
		return 0
	}
	if value >= 31 {
		return 31
	}
	return byte(value)
}
