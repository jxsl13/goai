package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Compare the scheduled and grouped paths against all pairs on every sweep.
func TestJacobiPruning(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 34))
	const m, n = 171, 43
	for _, shape := range []string{"dense", "groups", "dependent", "bridge", "extreme"} {
		a := tensor.New(tensor.F64, tensor.Shape{m, n})
		for i := range m {
			for j := range n {
				if shape == "dense" || i%5 == j%5 {
					a.SetF64(rng.Float64()-.5, i, j)
				}
			}
		}
		switch shape {
		case "dependent":
			for i := range m {
				a.SetF64(a.AtF64(i, 0), i, 5)
			}
		case "bridge":
			for j := range 5 {
				a.SetF64(1, m-1, j)
			}
		case "extreme":
			a.SetF64(0x1p-220, 0, 0)
		}
		col := toColMajor(a, m, n)
		groups := jacobiGroups(col)
		if (groups != nil) != (shape == "groups" || shape == "dependent") {
			t.Fatalf("unexpected groups for %s", shape)
		}
		vec := make([][]float64, n)
		for i := range n {
			vec[i] = make([]float64, n)
			vec[i][i] = 1
		}
		ref := jacobiSweep{col: col, vectors: vec}
		for range 100 {
			if ref.block(0, n, 0, n) <= jacobiTolerance {
				break
			}
		}
		for _, vectors := range []bool{false, true} {
			got, err := factorJacobi(a, vectors)
			if err != nil {
				t.Fatal(err)
			}
			for j := range n {
				if !slices.Equal(got.col[j], col[j]) {
					t.Fatalf("%s column %d differs", shape, j)
				}
				if vectors && !slices.Equal(got.vT[j*n:][:n], vec[j]) {
					t.Fatalf("%s vector %d differs", shape, j)
				}
			}
		}
	}
}

func TestPinvOrderedProducts(t *testing.T) {
	for _, shape := range []tensor.Shape{{51, 25}, {25, 51}, {96, 96}, {11, 7}} {
		m, n := shape[0], shape[1]
		input := tensor.New(tensor.F64, tensor.Shape{m + 1, n + 1})
		for i := range m {
			for j := range n {
				if i%4 == j%4 {
					input.SetF64(math.Cos(float64(i*7+j*j))+float64(i%7), i+1, j+1)
				}
			}
		}
		x, err := input.Slice(0, 1, m+1)
		if err != nil {
			t.Fatal(err)
		}
		x, err = x.Slice(1, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		u, s, v, err := SVD(x)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Pinv(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range n {
			for j := range m {
				var sum float64
				for k, sk := range s.Storage().F64() {
					if sk <= 1e-15*s.AtF64(0) {
						continue
					}
					scale := v.AtF64(i, k) * (1 / sk)
					sum += scale * u.AtF64(j, k)
				}
				if got.AtF64(i, j) != sum {
					t.Fatalf("%v [%d,%d] got %g want %g", shape, i, j, got.AtF64(i, j), sum)
				}
			}
		}
	}
}
