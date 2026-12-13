package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestQwen35SharedRotaryMatchesPerHeadCalculation(t *testing.T) {
	var work qwen35Workspace
	for _, tc := range []struct {
		pos, rows, dims int
		base            float64
	}{
		{0, 1, 64, 10000}, {7, 4, 64, 10000}, {1021, 2, 64, 10000}, {6, 2, 32, 1e6},
	} {
		angles := work.anglesForRows(tc.pos, tc.rows, tc.dims, tc.base)
		half := tc.dims / 2
		for row := range tc.rows {
			want := make([]float32, 128)
			for i := range want {
				want[i] = float32((i*47)%251-125) / 64
			}
			got := slices.Clone(want)
			for i := range half {
				theta := float64(tc.pos+row) * math.Pow(tc.base, -2*float64(i)/float64(tc.dims))
				sin, cos := math.Sincos(theta)
				a, b := float64(want[i]), float64(want[i+half])
				want[i] = float32(a*cos - b*sin)
				want[i+half] = float32(a*sin + b*cos)
			}
			rotateQwen35Head(got, angles[row*half:][:half])
			if !slices.Equal(got, want) {
				t.Fatalf("position %d width %d base %g changed rounding", tc.pos+row, tc.dims, tc.base)
			}
		}
	}
}
