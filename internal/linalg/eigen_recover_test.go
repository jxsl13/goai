package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestRecoverBasis(t *testing.T) {
	// Odd dimensions exercise the final partial projection panel.
	const n = 145
	for _, kind := range []string{"dense", "tridiagonal", "cluster", "split", "tiny", "huge"} {
		rng := rand.New(rand.NewPCG(314, 19))
		a := make([]float64, n*n)
		for i := range n {
			for j := 0; j <= i; j++ {
				v := rng.NormFloat64()
				switch kind {
				case "tridiagonal":
					if i-j > 1 {
						v = 0
					}
				case "cluster":
					v *= 1e-12
					if i == j {
						v += 1
					}
				case "split":
					if j < n/2 && i >= n/2 {
						v = 0
					}
				case "tiny":
					v *= 1e-150
				case "huge":
					v *= 1e150
				}
				a[i*n+j], a[j*n+i] = v, v
			}
		}
		z := slices.Clone(a)
		h, e := make([]float64, n), make([]float64, n)
		first := tridiagonalize(z, n, h, e)
		q := make([]float64, n*n)
		savedZ, savedH, savedE := slices.Clone(z), slices.Clone(h), slices.Clone(e)
		ok := recoverBasis(z, q, h, e, first)
		if !slices.Equal(z, savedZ) || !slices.Equal(e, savedE) {
			t.Fatalf("%s changed reduction", kind)
		}
		if kind != "dense" && kind != "tridiagonal" {
			if ok || !slices.Equal(h, savedH) || !slices.Equal(q, make([]float64, n*n)) {
				t.Fatalf("%s: unsafe fallback state", kind)
			}
			continue
		}
		if !ok {
			t.Fatalf("%s: unexpected fallback", kind)
		}
		for i, w := range h {
			x := q[i*n:][:n]
			for j := range n {
				var dot, sum float64
				for l, v := range x {
					dot += v * q[j*n+l]
					sum += v * a[j*n+l]
				}
				if j == i {
					dot--
				}
				if !(math.Abs(dot) < 1e-11 && math.Abs(sum-w*x[j]) < 1e-11) {
					t.Fatalf("%s pair %d row %d overlap %g residual %g", kind, i, j, dot, sum-w*x[j])
				}
			}
		}
	}
}

func TestTwistGuards(t *testing.T) {
	if normalizeTwist([]float64{math.NaN(), 1}, []float64{1, 2}, []float64{0, 1}, 2, 1) {
		t.Fatal("accepted nonfinite vector")
	}
	if normalizeTwist([]float64{1, 0}, []float64{1, 2}, []float64{0, 1}, 1, 1) {
		t.Fatal("accepted large residual")
	}
	if checkBasis([]float64{1, 0, 1, 0}, []float64{1, 1.01}, []float64{0, 0}, []float64{1, 1.01}, 1) {
		t.Fatal("accepted duplicated vectors")
	}
}

// A constant tridiagonal has an analytic spectrum. Odd sizes include
// an eigenvalue at the diagonal itself, so a shift can hit a zero pivot.
func TestSymEigRecoveryScales(t *testing.T) {
	const n = 145
	for _, exp := range []int{-500, -200, 0, 200, 500} {
		s := math.Ldexp(1, exp)
		a := make([][]float64, n)
		for i := range a {
			a[i] = make([]float64, i+1)
			a[i][i] = 2 * s
			if i > 0 {
				a[i][i-1] = s
			}
		}
		vals, q := SymEig(a)
		for j, x := range q {
			want := 2 + 2*math.Cos(float64(j+1)*math.Pi/(n+1))
			if !(math.Abs(vals[j]/s-want) < 1e-12) {
				t.Fatalf("exp %d pair %d value %g want %g", exp, j, vals[j]/s, want)
			}
			var norm float64
			for i, v := range x {
				r := (2 - want) * v
				if i > 0 {
					r += x[i-1]
				}
				if i+1 < n {
					r += x[i+1]
				}
				if !(math.Abs(r) < 1e-11) {
					t.Fatalf("exp %d pair %d residual %g", exp, j, r)
				}
				norm += v * v
			}
			if !(math.Abs(norm-1) < 1e-11) {
				t.Fatalf("exp %d pair %d norm squared %g", exp, j, norm)
			}
		}
	}
}
