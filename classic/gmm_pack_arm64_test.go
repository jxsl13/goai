//go:build !purego

package classic

import (
	"math"
	"testing"
)

func TestGMMPackEightPairs(t *testing.T) {
	for d := 3; d <= 131; d++ {
		rows := make([][]float64, 8)
		for i := range rows {
			rows[i] = make([]float64, d+1)[1:]
			for j := range rows[i] {
				rows[i][j] = float64(1000*i + j)
			}
			rows[i][0] = math.Copysign(0, -1)
		}
		n := 8 * (d &^ 1)
		out := make([]float64, n+2)
		out[0], out[n+1] = 11, 13
		gmmPack8(&out[1], &rows[0], d/2)
		if out[0] != 11 || out[n+1] != 13 {
			t.Fatalf("width %d overrun", d)
		}
		for index, v := range out[1 : n+1] {
			if math.Float64bits(v) != math.Float64bits(rows[index%8][index/8]) {
				t.Fatalf("width %d index %d", d, index)
			}
		}
	}
}
