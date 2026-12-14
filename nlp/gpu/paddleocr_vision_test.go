package gpu

import (
	"math"
	"testing"
)

// TestMRoPEAngles pins the multimodal rotary layout PaddleOCR-VL uses:
// contiguous sections of frequency pairs read the temporal, height and width
// positions in turn. A row with one position on every axis must reduce to
// plain RoPE, which is what keeps text-only decoding on the shared path.
func TestMRoPEAngles(t *testing.T) {
	frequencies := []float32{1, .5, .25, .125, .0625, .03125}
	sections := [4]int{1, 2, 3, 0}
	const divisor = 2.0
	angles := make([]float32, 2*2*len(frequencies))
	mropeAngles(angles, frequencies, sections, divisor, func(row int) [3]int {
		if row == 0 {
			return [3]int{7, 7, 7}
		}
		return [3]int{3, 5, 11}
	})
	axes := []int{0, 1, 1, 2, 2, 2}
	for row, coords := range [][3]int{{7, 7, 7}, {3, 5, 11}} {
		for pair, f := range frequencies {
			sin, cos := math.Sincos(float64(coords[axes[pair]]) * float64(f) / divisor)
			i := 2 * (row*len(frequencies) + pair)
			if angles[i] != float32(cos) || angles[i+1] != float32(sin) {
				t.Fatalf("row %d pair %d: got (%v, %v), want (%v, %v)", row, pair, angles[i], angles[i+1], float32(cos), float32(sin))
			}
		}
	}
}
