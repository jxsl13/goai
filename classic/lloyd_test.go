package classic

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func BenchmarkLloydGeometry(b *testing.B) {
	for _, shape := range [][3]int{{256, 2, 3}, {2000, 20, 3}, {4000, 20, 8}, {4096, 16, 16}, {16384, 32, 32}, {8192, 128, 8}, {4096, 4, 64}} {
		n, d, k := shape[0], shape[1], shape[2]
		b.Run(fmt.Sprintf("n%d_d%d_k%d", n, d, k), func(b *testing.B) {
			x, _ := spatialData(n, d)
			for b.Loop() {
				if _, _, err := KMeans(x, x[:k], 100); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestLloydAssign(t *testing.T) {
	rng := rand.New(rand.NewPCG(81, 11))
	for _, k := range []int{1, 2, 3, 4, 6, 8, 10, 16, 31, 32, 64, 126} {
		for _, n := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 31, 67, 513} {
			scores, norms := make([]float64, n*k), make([]float64, k)
			for j := range norms {
				norms[j] = rng.Float64()
			}
			for p := range scores {
				scores[p] = rng.NormFloat64()
			}
			for i := range n {
				row := scores[i*k : (i+1)*k]
				switch i % 6 {
				case 0:
					for c := range row {
						row[c] = norms[c] / 2
					}
				case 1:
					row[rng.IntN(k)] = math.NaN()
				case 2:
					row[0] = math.NaN()
				case 3:
					row[rng.IntN(k)] = math.Inf(1)
				case 4:
					row[rng.IntN(k)] = math.MaxFloat64
				}
			}
			want, got := make([]int, n), make([]int, n)
			for round := range 2 {
				a := lloydAssignScalar(want, scores, norms)
				b := lloydAssign(got, scores, norms)
				if a != b || !slices.Equal(got, want) {
					t.Fatalf("round %d n%d k%d changed %v/%v got %v want %v", round, n, k, b, a, got, want)
				}
			}
		}
	}
}

func TestLloydAccumulate(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 438))
	for d := 0; d <= 135; d++ {
		const n, k = 113, 9
		labels := make([]int, n)
		x := make([]float64, n*d)
		for i := range labels {
			labels[i] = rng.IntN(k - 1)
		}
		for i := range x {
			x[i] = rng.NormFloat64()
		}
		want, got := make([]float64, k*d), make([]float64, k*d)
		a, b := make([]int, k), make([]int, k)
		lloydAccumulateScalar(x, labels, a, want, d)
		lloydAccumulate(x, labels, b, got, d)
		if !slices.Equal(a, b) || !slices.Equal(want, got) {
			t.Fatalf("accumulator mismatch at width %d", d)
		}
	}
}

func TestLloydSingleCenter(t *testing.T) {
	x := [][]float64{{1, 4}, {2, -6}, {3, 11}}
	initial := [][]float64{{10, 20}}
	for _, steps := range []int{-1, 0, 1, 100} {
		centers, labels, err := KMeans(x, initial, steps)
		want := []float64{2, 3}
		if steps < 1 {
			want = []float64{10, 20}
		}
		if err != nil || len(centers) != 1 || !slices.Equal(centers[0], want) || !slices.Equal(labels, []int{0, 0, 0}) {
			t.Fatalf("steps=%d centers=%v labels=%v err=%v", steps, centers, labels, err)
		}
		centers[0][0] = 42
		if initial[0][0] != 10 {
			t.Fatal("center aliases initial data")
		}
	}
}

func TestLloydParallelAssignment(t *testing.T) {
	for _, k := range []int{3, 8, 17, 32} {
		const n = 4117
		rng := rand.New(rand.NewPCG(4, 23))
		scores, norms := make([]float64, n*k), make([]float64, k)
		for i := range scores {
			scores[i] = rng.NormFloat64()
		}
		for i := range norms {
			norms[i] = rng.Float64()
		}
		a, b := make([]int, n), make([]int, n)
		flags := make([]bool, 11)
		for repeat := range 2 {
			if lloydAssignScalar(a, scores, norms) != lloydParallel(b, scores, norms, flags) || !slices.Equal(a, b) {
				t.Fatalf("parallel assignments differ k=%d repeat=%d", k, repeat)
			}
		}
	}
}
