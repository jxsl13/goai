//go:build !purego

package vision

import "syscall"

func init() {
	if flag, err := syscall.SysctlUint32("hw.optional.arm.FEAT_I8MM"); err == nil && flag != 0 {
		nativeResample.prepare = prepareDots
	}
}

// Accumulate the weighted sum as three exact byte dot products.
// Decompose each coefficient into balanced base-256 digits, preserving
// the original 22-bit scale. Reuse the tap storage for the packed vectors.
func prepareDots(taps []bicubicTap, rows int) horizontalFilter {
	// The setup cost needs enough rows and a wide interior window.
	if rows < 32 || len(taps[len(taps)/2].weights) < 16 {
		return horizontal8
	}
	// Check the whole bank before changing any coefficient.
	for _, t := range taps {
		for _, w := range t.weights {
			if w < -0x808080 || w > 0x7f7f7f {
				return horizontal8
			}
		}
	}
	for _, t := range taps {
		for begin := 0; begin < len(t.weights); begin += 16 {
			group := t.weights[begin:min(begin+16, len(t.weights))]
			var packed [12]uint32
			// Adding the digit bias propagates carries before toggling
			// each sign bit. Store one vector per digit in little-endian
			// memory order. The final group may use eight lanes.
			stride := len(group) / 4
			for i := range stride {
				w := (*[4]int32)(group[i*4:])
				a, b := uint32(w[0]+0x808080)^0x808080, uint32(w[1]+0x808080)^0x808080
				c, d := uint32(w[2]+0x808080)^0x808080, uint32(w[3]+0x808080)^0x808080
				packed[i] = packBytes(a, b, c, d)
				packed[stride+i] = packBytes(a>>8, b>>8, c>>8, d>>8)
				packed[2*stride+i] = packBytes(a>>16, b>>16, c>>16, d>>16)
			}
			for i, v := range packed[:len(group)*3/4] {
				group[i] = int32(v)
			}
		}
	}
	return horizontalDots
}

func packBytes(a, b, c, d uint32) uint32 {
	return a&255 | (b&255)<<8 | (c&255)<<16 | d<<24
}

func horizontalDots(out, in []byte, step int, taps []bicubicTap) {
	rgbDots(&out[0], &in[0], &taps[0], len(taps), step)
}

//go:noescape
func rgbDots(dst, src *byte, taps *bicubicTap, count, step int)
