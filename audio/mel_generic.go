//go:build !arm64 || purego

package audio

import "math"

func melEnd(samples []float32) int {
	end := len(samples)
	// Test eight magnitudes per branch. Discard only the sign bits,
	// preserving subnormals and nonfinite values for validation.
	if end == 0 || samples[end-1] != 0 {
		return end
	}
	for end >= 8 {
		x := (*[8]float32)(samples[end-8:])
		bits := math.Float32bits(x[0]) | math.Float32bits(x[1]) | math.Float32bits(x[2]) | math.Float32bits(x[3]) |
			math.Float32bits(x[4]) | math.Float32bits(x[5]) | math.Float32bits(x[6]) | math.Float32bits(x[7])
		if bits<<1 != 0 {
			break
		}
		end -= 8
	}
	for end > 0 && samples[end-1] == 0 {
		end--
	}
	return end
}

func melWindow(dst *[400]float64, src *[400]float32, weights *[400]float64) {
	for j, w := range weights {
		dst[j] = float64(src[j]) * w
	}
}

func melNormalize(row []float32, floor float32) {
	for i, v := range row {
		row[i] = (max(v, floor) + 4) * .25
	}
}

func melFill(dst []float32, value float32) {
	// Seed a cache-sized span and copy from it for longer outputs.
	seed := dst[:min(len(dst), 1024)]
	for i := range seed {
		seed[i] = value
	}
	for i := len(seed); i < len(dst); i += len(seed) {
		copy(dst[i:], seed)
	}
}
