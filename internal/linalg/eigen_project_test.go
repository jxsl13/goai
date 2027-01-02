package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestEigenProjectDense(t *testing.T) {
	rng := rand.New(rand.NewPCG(724, 148))
	for _, n := range []int{8, 96, 129, 257} {
		z := make([]float64, n*n)
		for i := range z {
			z[i] = rng.NormFloat64()
		}
		h, e := make([]float64, n), make([]float64, n)
		tridiagonalize(z, n, h, e)
		for _, from := range []int{2, n / 2, n - 2, n - 1} {
			buf := make([]float64, n*basisWidth+2)
			buf[0], buf[len(buf)-1] = 37, 43
			panel := buf[1 : len(buf)-1]
			for i := range panel {
				panel[i] = rng.NormFloat64()
			}
			want := slices.Clone(panel)
			for i := from; i < n; i++ {
				for col := range basisWidth {
					var dot float64
					for j, v := range z[i*n:][:i] {
						dot += v * want[j*basisWidth+col]
					}
					for j, s := range scaledReflector(z, n, i) {
						want[j*basisWidth+col] -= dot * s
					}
				}
			}
			projectDense(panel, z, n, from)
			if buf[0] != 37 || buf[len(buf)-1] != 43 {
				t.Fatal("overwrote panel guard")
			}
			for i, v := range panel {
				if !(math.Abs(v-want[i]) < 1e-12) {
					t.Fatalf("n=%d from=%d index=%d got %g want %g", n, from, i, v, want[i])
				}
			}
		}
	}
}

func TestBasisOverlapTails(t *testing.T) {
	for n := 0; n < 36; n++ {
		x, y := make([]float64, n), make([]float64, n)
		var want float64
		for i := range x {
			x[i] = float64(i - 13)
			y[i] = float64(2*i + 1)
			want += x[i] * y[i]
		}
		if got := basisOverlap(x, y); got != want {
			t.Fatalf("length %d got %g want %g", n, got, want)
		}
	}
}

// A two-by-two matrix with diagonal (0,3) and off-diagonal 2
// has roots -1 and 4. Shift slightly outside each root so the
// safer pivot moves from left to right without an exact tie.
func TestTwistVectorEndpoints(t *testing.T) {
	d, e := []float64{0, 3}, []float64{0, 2}
	x, right := []float64{math.NaN(), math.NaN()}, []float64{math.NaN(), math.NaN()}
	for _, tc := range []struct {
		shift float64
		want  []float64
	}{
		{-1.125, []float64{1, -2 / 4.125}},
		{4.125, []float64{2 / 4.125, 1}},
	} {
		twistVector(x, d, e, tc.shift, right)
		if !slices.Equal(x, tc.want) {
			t.Fatalf("shift %g got %v want %v", tc.shift, x, tc.want)
		}
	}
}
