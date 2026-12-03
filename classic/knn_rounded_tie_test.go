package classic

import (
	"math"
	"slices"
	"testing"
)

func TestKNNRoundedEuclideanTies(t *testing.T) {
	// 1 + 2^-52 has a distinct squared distance but the same rounded root as 1.
	x := make([][]float64, 65)
	for i := range x {
		x[i] = []float64{float64(i + 4), 0}
	}
	x[0] = []float64{1, math.Ldexp(1, -26)}
	x[1] = []float64{1, 0}
	x[2] = []float64{-1, math.Ldexp(1, -26)}
	x[3] = []float64{-1, 0}
	q := []float64{0, 0}
	if got, want := knnDist(q, x[0], KNNEuclidean), knnDist(q, x[1], KNNEuclidean); got != want {
		t.Fatalf("fixture roots differ: %g and %g", got, want)
	}
	tree := buildBallTree(x, ballL2)
	for k := 1; k <= 5; k++ {
		want := nearest(x, q, knnConfig{k: k, metric: KNNEuclidean})
		if got := tree.kNN(q, k); !slices.Equal(got, want) {
			t.Fatalf("k=%d: got %v, want %v", k, got, want)
		}
	}
}
