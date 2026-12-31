package nn

import (
	"math"
	"slices"
	"testing"
)

func TestTrainingExperts(t *testing.T) {
	var ids [16]int
	var scores [16]float64
	for _, n := range []int{2, 8, 33, 64, 128, 256, 513} {
		row := make([]float64, n)
		for k := 1; k <= min(16, n/2); k++ {
			for r := range 32 {
				for i := range row {
					row[i] = float64((i*71+r*17)%47) / 13
				}
				switch r {
				case 0:
					clear(row)
				case 1:
					row[0], row[1] = 0, math.SmallestNonzeroFloat64
				case 2:
					row[0] = math.Inf(-1)
				case 3:
					row[n-1] = math.Inf(1)
				case 4:
					row[n/2] = math.NaN()
				case 5:
					for j := range row {
						row[j] = math.Inf(-1)
					}
				case 6:
					for j := range row {
						row[j] = math.Float64frombits(math.Float64bits(-1) + uint64(j))
					}
				case 7:
					row[n-1] = 1000
				}
				want, _ := TopKGating(row, k)
				got := trainingExperts(row, ids[:k], scores[:k])
				if !slices.Equal(got, want) {
					t.Fatalf("n=%d k=%d row=%d got %v want %v", n, k, r, got, want)
				}
			}
		}
	}
}
