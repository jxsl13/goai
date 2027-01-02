//go:build !purego

package audio

//go:noescape
func melWindow(dst *[400]float64, src *[400]float32, weights *[400]float64)

//go:noescape
func melNormalize16(row *float32, blocks int, floor float32)

//go:noescape
func melZeroTail(end *float32, blocks int) int

func melEnd(samples []float32) int {
	end := len(samples)
	if end >= 16 && samples[end-1] == 0 {
		end -= 16 * melZeroTail(&samples[end-16], end/16)
	}
	for end > 0 && samples[end-1] == 0 {
		end--
	}
	return end
}

func melNormalize(row []float32, floor float32) {
	if blocks := len(row) / 16; blocks != 0 {
		melNormalize16(&row[0], blocks, floor)
		row = row[16*blocks:]
	}
	for i, v := range row {
		row[i] = (max(v, floor) + 4) * .25
	}
}

//go:noescape
func melFill16(row *float32, blocks int, value float32)

func melFill(dst []float32, value float32) {
	// Both supported filter bank sizes are multiples of 16.
	melFill16(&dst[0], len(dst)/16, value)
}
