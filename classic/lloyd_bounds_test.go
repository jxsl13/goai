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

func TestLloydRankFour(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 92))
	for k := 2; k <= lloydLimit; k++ {
		width := (k + 7) &^ 7
		scores, norms := make([]float64, 4*width), make([]float64, k)
		for i := range norms {
			norms[i] = float64(i % 7)
		}
		for trial := range 10 {
			for r := range 4 {
				for j := range width {
					v := math.NaN()
					if j < k {
						v = rng.NormFloat64()
						if trial == 0 {
							v = norms[j] / 2
						}
						if trial == 1 {
							v = float64(j) + norms[j]/2
						}
						if trial == 2 {
							v = math.Round(v)
						}
					}
					scores[r*width+j] = v
				}
			}
			var out lloydRanks
			lloydRankFour(&out, scores, norms, width)
			for r := range 4 {
				best := 0
				first, second := math.Inf(1), math.Inf(1)
				for c, norm := range norms {
					v := norm - 2*scores[r*width+c]
					if v < first {
						best, first, second = c, v, first
					} else if v < second {
						second = v
					}
				}
				if out.best[r] != best || out.first[r] != first || out.second[r] != second {
					t.Fatalf("k=%d trial=%d row=%d got %v want %d %g %g", k, trial, r, out, best, first, second)
				}
			}
		}
	}
}

func TestLloydGroupedOrder(t *testing.T) {
	const n, k = 2083, 11
	for _, d := range []int{8, 24, 32, 128} {
		x, _ := spatialData(n, d)
		for i := range x {
			x[i] = slices.Clone(x[i])
		}
		labels := make([]int, n)
		sums, counts := make([]float64, k*d), make([]int, k)
		update := lloydGroupedUpdate(x, labels, counts, sums, d)
		for trial := range 3 {
			clear(sums)
			clear(counts)
			want, nums := make([]float64, k*d), make([]int, k)
			for i, row := range x {
				c := 0
				switch trial {
				case 1:
					c = i % k
				case 2:
					if i < 36 {
						c = 1 + i%9
					}
				}
				labels[i] = c
				nums[c]++
				for j, v := range row {
					want[c*d+j] += v
				}
			}
			update()
			if !slices.Equal(counts, nums) || !slices.Equal(sums, want) {
				t.Fatalf("d=%d trial=%d grouped sums or counts differ", d, trial)
			}
		}
	}
}
