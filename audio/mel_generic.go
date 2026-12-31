//go:build !arm64 || purego

package audio

func melEnd(samples []float32) int {
	end := len(samples)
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
