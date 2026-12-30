package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestEigenRotationStrips(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 17))
	for _, n := range []int{7, 8, 15, 16, 17, 95, 96, 97, 129, 257} {
		z := make([]float64, n*n)
		for i := range z {
			z[i] = rng.NormFloat64()
		}
		want := slices.Clone(z)
		packed := make([]float64, n*n)
		packStrips(z, packed, n, false)
		var log rotationLog
		for k := range 19 {
			high := rng.IntN(n - 1)
			log.sweeps = append(log.sweeps, sweep{high, len(log.pairs)})
			count := rng.IntN(high + 2)
			if k == 0 {
				count = high + 1
			}
			for p := range count {
				s, c := math.Sincos(rng.Float64())
				log.pairs = append(log.pairs, rotation{c, s})
				i := high - p
				for j := range n {
					x, y := want[i*n+j], want[(i+1)*n+j]
					want[i*n+j], want[(i+1)*n+j] = c*x-s*y, s*x+c*y
				}
			}
			if k%4 == 0 {
				log.flush(packed, n)
			}
		}
		log.flush(packed, n)
		if len(log.pairs) != 0 || len(log.sweeps) != 0 {
			t.Fatal("unconsumed sweeps")
		}
		packStrips(z, packed, n, true)
		for i, x := range z {
			if !(math.Abs(x-want[i]) < 1e-13) {
				t.Fatalf("n=%d entry %d differs", n, i)
			}
		}
	}
}

func TestEigenSparseReflectors(t *testing.T) {
	rng := rand.New(rand.NewPCG(145, 17))
	const n = 137
	for _, band := range []int{1, 2, 7, 28, n - 1} {
		a := make([][]float64, n)
		for i := range a {
			a[i] = make([]float64, n)
			for j := max(0, i-band); j <= i; j++ {
				if rng.IntN(5) == 0 {
					continue
				}
				x := rng.NormFloat64()
				a[i][j], a[j][i] = x, x
			}
		}
		w, q := SymEig(a)
		vals, vecs := SymEigTop(a, 9)
		if !slices.Equal(vals, w[:9]) {
			t.Fatal("partial spectrum differs")
		}
		for _, vectors := range [][][]float64{q, vecs} {
			for col, v := range vectors {
				var norm float64
				for i, row := range a {
					var dot float64
					for j, x := range row {
						dot += x * v[j]
					}
					if !(math.Abs(dot-w[col]*v[i]) < 1e-10) {
						t.Fatalf("band=%d col=%d row=%d residual", band, col, i)
					}
					norm += v[i] * v[i]
				}
				if !(math.Abs(norm-1) < 1e-10) {
					t.Fatalf("band=%d col=%d norm=%g", band, col, norm)
				}
			}
		}
	}
}
