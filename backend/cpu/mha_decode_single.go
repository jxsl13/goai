package cpu

import "math"

// A softmax over one finite score is exactly one. This applies both to
// the first cached token and to the final token of a one-key window.
func singleKeyDecodeF32(q, k, v, out []float32, g mhaGeo) bool {
	if g.sq != 1 || (g.sk != 1 && g.window != 1) || !(math.Abs(g.scale) <= math.MaxFloat32) {
		return false
	}
	start := (g.sk - 1) * g.kvDM
	key, value := k[start:][:g.kvDM], v[start:][:g.kvDM]
	// Float32 queries, keys and a float32-range scale cannot overflow the
	// float64 score, even at the largest representable head width. The
	// relative position of the sole key is zero for ALiBi.
	for _, row := range [][]float32{q[:g.dm], key} {
		for _, x := range row {
			if math.Float32bits(x)&0x7fffffff >= 0x7f800000 {
				return false
			}
		}
	}
	for _, x := range value {
		bits := math.Float32bits(x)
		// The arithmetic kernel adds each weighted value to positive zero.
		// Replay it for signed zero and nonfinite values, including NaNs.
		if bits == 1<<31 || bits&0x7fffffff >= 0x7f800000 {
			return false
		}
	}
	for h := range g.heads {
		first := h / g.rep * g.dk
		copy(out[h*g.dk:][:g.dk], value[first:][:g.dk])
	}
	return true
}
