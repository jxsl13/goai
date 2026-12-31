package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Recompute all center scores on every iteration, without pruning or
// parallel updates. The common point norm is absent from both rankings.
func exhaustiveLloyd(x, init [][]float64, steps int) ([][]float64, []int) {
	centers := copyMatrix(init)
	k, d := len(init), len(x[0])
	labels := make([]int, len(x))
	norms := make([]float64, k)
	counts := make([]int, k)
	sums := gmmRows(k, d)
	for range steps {
		for c, row := range centers {
			norms[c] = 0
			for _, v := range row {
				norms[c] += v * v
			}
			counts[c] = 0
			clear(sums[c])
		}
		for i, row := range x {
			best := 0
			var score float64
			for c, center := range centers {
				var dot float64
				for j, v := range row {
					dot += v * center[j]
				}
				candidate := norms[c] - 2*dot
				if c == 0 || candidate < score {
					best, score = c, candidate
				}
			}
			labels[i] = best
			counts[best]++
			for j, v := range row {
				sums[best][j] += v
			}
		}
		for c, row := range centers {
			if counts[c] > 0 {
				for j := range row {
					row[j] = sums[c][j] / float64(counts[c])
				}
			}
		}
	}
	return centers, labels
}

func TestLloydBoundedAgainstExhaustive(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 469))
	for _, shape := range [][3]int{{3, 1, 2}, {11, 2, 7}, {41, 4, 8}, {121, 9, 13}, {259, 11, 16}, {257, 17, 31}, {513, 33, 17}, {107, 7, 96}, {1031, 129, 8}} {
		n, d, k := shape[0], shape[1], shape[2]
		for _, kind := range []string{"random", "ties", "offset", "tiny", "huge"} {
			x := gmmRows(n, d)
			for _, row := range x {
				for j := range row {
					v := rng.NormFloat64()
					switch kind {
					case "ties":
						v = math.Round(v)
					case "offset":
						v += 1e10
					case "tiny":
						v *= 1e-151
					case "huge":
						v *= 1e146
					}
					row[j] = v
				}
			}
			init := copyMatrix(x[:k])
			if k > 2 {
				copy(init[1], init[0])
			}
			for _, steps := range []int{2, 3, 11} {
				want, labels := exhaustiveLloyd(x, init, steps)
				got, actual := copyMatrix(init), make([]int, n)
				lloydBounded(x, got, actual, d, steps)
				if !slices.Equal(labels, actual) {
					t.Fatalf("%v %s steps=%d labels differ", shape, kind, steps)
				}
				for c, row := range got {
					if !slices.Equal(row, want[c]) {
						t.Fatalf("%v %s steps=%d center %d", shape, kind, steps, c)
					}
				}
			}
		}
	}
}

func TestLloydBoundedScatteredRows(t *testing.T) {
	for _, tc := range []lloydCase{{"plane", 1031, 2, 9, 37, .4}, {"odd", 1157, 19, 17, 29, .7}} {
		x, _ := tc.data()
		for i := range x {
			x[i] = slices.Clone(x[i])
		}
		init := copyMatrix(x[:tc.k])
		original := copyMatrix(init)
		want, labels := exhaustiveLloyd(x, init, tc.steps)
		got, actual, err := KMeans(x, init, tc.steps)
		if err != nil || !slices.Equal(actual, labels) {
			t.Fatalf("%s labels differ: %v", tc.name, err)
		}
		for i := range got {
			if !slices.Equal(got[i], want[i]) || !slices.Equal(init[i], original[i]) || !slices.Equal(x[i], original[i]) {
				t.Fatalf("%s center %d mismatch or input changed", tc.name, i)
			}
		}
	}
}
