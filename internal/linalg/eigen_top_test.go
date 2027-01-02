package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestSymEigTop(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 33))
	for _, n := range []int{1, 17, 48, 53, 96, 129} {
		for _, kind := range []string{"dense", "diagonal", "clustered", "disconnected"} {
			a := make([][]float64, n)
			for i := range a {
				a[i] = make([]float64, n)
			}
			for i := range n {
				for j := 0; j <= i; j++ {
					v := rng.NormFloat64()
					switch kind {
					case "diagonal":
						v = 0
						if i == j {
							v = float64(j % 3)
						}
					case "clustered":
						v *= 1e-10
						if i == j {
							v += 2
						}
					case "disconnected":
						if (i < n/2) != (j < n/2) {
							v = 0
						}
					}
					a[i][j], a[j][i] = v, v
				}
			}
			vals, vectors := SymEig(a)
			for _, k := range []int{1, max(1, n/3), n} {
				got, rows := SymEigTop(a, k)
				if !slices.Equal(got, vals[:k]) || len(rows) != k {
					t.Fatalf("%s n=%d k=%d eigenvalues differ", kind, n, k)
				}
				for i, row := range rows {
					var dot float64
					for j, v := range row {
						dot += v * vectors[i][j]
					}
					if !(math.Abs(math.Abs(dot)-1) < 1e-10) {
						t.Fatalf("%s n=%d k=%d eigenvector %d dot=%g", kind, n, k, i, dot)
					}
				}
			}
		}
	}
}

func TestSymEigTopReuse(t *testing.T) {
	// Keep previous results live across solves of different sizes.
	// A diagonal input also has a zero rotation budget.
	var saved [][]float64
	var want [][]float64
	for _, n := range []int{129, 64, 97, 48, 129} {
		a := make([][]float64, n)
		for i := range a {
			a[i] = make([]float64, n)
			a[i][i] = float64(i + 1)
			if n%2 == 1 && i > 0 {
				a[i-1][i], a[i][i-1] = .25, .25
			}
		}
		vals, q := SymEigTop(a, 7)
		for c, v := range q {
			for i, row := range a {
				var sum float64
				for j, u := range row {
					sum += u * v[j]
				}
				if !(math.Abs(sum-vals[c]*v[i]) < 1e-10) {
					t.Fatalf("n=%d col=%d row=%d residual", n, c, i)
				}
			}
			saved = append(saved, v)
			want = append(want, slices.Clone(v))
		}
	}
	if !slices.EqualFunc(saved, want, slices.Equal[[]float64]) {
		t.Fatal("later solve overwrote returned vectors")
	}
}

func TestSymEigTopScaledTriangle(t *testing.T) {
	// The tridiagonal matrix with diagonal 2 and adjacent entries 1
	// has a known spectrum. At the extreme scales, directly squaring
	// both coordinates of a rotation would underflow or overflow.
	const n = 65
	for _, exp := range []int{-600, -480, 0, 510, 600} {
		scale := math.Ldexp(1, exp)
		a := make([][]float64, n)
		for i := range a {
			a[i] = make([]float64, i+1)
			a[i][i] = 2 * scale
			if i > 0 {
				a[i][i-1] = scale
			}
		}
		for _, k := range []int{9, n} {
			vals, vecs := SymEigTop(a, k)
			for j, v := range vecs {
				want := 2 + 2*math.Cos(float64(j+1)*math.Pi/(n+1))
				if !(math.Abs(vals[j]/scale-want) < 1e-12) {
					t.Fatalf("exp=%d k=%d eigenvalue %d = %g, want %g", exp, k, j, vals[j]/scale, want)
				}
				var norm float64
				for i, x := range v {
					z := 2 * x
					if i > 0 {
						z += v[i-1]
					}
					if i+1 < n {
						z += v[i+1]
					}
					if !(math.Abs(z-want*x) < 1e-11) {
						t.Fatalf("exp=%d k=%d vector %d row %d residual", exp, k, j, i)
					}
					norm += x * x
				}
				if !(math.Abs(norm-1) < 1e-11) {
					t.Fatalf("exp=%d k=%d vector %d norm squared %g", exp, k, j, norm)
				}
			}
		}
	}
}
