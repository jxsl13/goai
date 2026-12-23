package gpu

import (
	"image"
	"math"
	"testing"
)

func TestQwenVisionAnglesUseSeparateAxes(t *testing.T) {
	frequencies := []float32{1, .5, .25, .125}
	sections := qwenVisionSections([]any{uint32(2), uint32(1), uint32(1), uint32(0)}, 4)
	angles := make([]float32, 16)
	// Grid locations 4 and 5 in a 3×2 grid are (1,1) and (2,1).
	qwenVisionAngles(angles, frequencies, sections, image.Pt(3, 2), 5, 4, 1)
	for row, expected := range [][4]float64{{5, 6 * .5, 6 * .25, 5 * .125}, {5, 6 * .5, 7 * .25, 5 * .125}} {
		for pair, position := range expected {
			sin, cos := math.Sincos(position)
			offset := (row*4 + pair) * 2
			if math.Abs(float64(angles[offset])-cos) > 1e-6 ||
				math.Abs(float64(angles[offset+1])-sin) > 1e-6 {
				t.Fatalf("row %d pair %d did not use angle %g: %v", row, pair, position, angles[offset:offset+2])
			}
		}
	}
}
