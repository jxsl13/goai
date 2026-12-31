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

func TestDisjointFactors(t *testing.T) {
	// Include zero rows, tied norms, a truncated column and an empty column.
	const m, n = 47, 19
	for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
		for _, strided := range []bool{false, true} {
			a := tensor.New(dtype, tensor.Shape{m, n + 2})
			if strided {
				var err error
				a, err = tensor.New(dtype, tensor.Shape{n + 2, m}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
			}
			a, err := a.Slice(1, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			for j := 1; j < n; j++ {
				a.SetF64(3, j, j)
				a.SetF64(-4, n+j, j)
			}
			a.SetF64(12, 2*n, 8)
			a.SetF64(1e-17, 1, 1)
			a.SetF64(0, n+1, 1)
			trans, err := a.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range []*tensor.Tensor{a, trans} {
				f, err := factorSVD(x, true)
				if err != nil || len(f.entries) != m || f.col != nil || f.vT != nil {
					t.Fatal("expected compact disjoint factors")
				}
				u, s, v, err := SVD(x)
				if err != nil {
					t.Fatal(err)
				}
				if s.AtF64(0) != 13 || s.AtF64(1) != 5 || s.AtF64(n-1) != 0 {
					t.Fatal("wrong singular values")
				}
				p, err := Pinv(x)
				if err != nil {
					t.Fatal(err)
				}
				for i := range x.Shape()[0] {
					for j := range x.Shape()[1] {
						var got float64
						for k, sk := range s.Storage().F64() {
							got += u.AtF64(i, k) * sk * v.AtF64(j, k)
						}
						value := x.AtF64(i, j)
						if !(math.Abs(got-value) < 1e-15) {
							t.Fatalf("reconstruction (%d,%d) %g want %g", i, j, got, value)
						}
						col := j
						if f.wide {
							col = i
						}
						var want float64
						if col > 1 {
							want = value / 25
						}
						if col == 8 {
							want = value / 169
						}
						if !(math.Abs(p.AtF64(j, i)-want) < 1e-15) {
							t.Fatalf("pinv (%d,%d) got %g want %g", j, i, p.AtF64(j, i), want)
						}
					}
				}
			}
			// Opposite entries in different blocks must still reject the shortcut.
			a.SetF64(1, m-1, 0)
			a.SetF64(-1, m-1, n-1)
			if _, ok := disjointSpectrum(a, m, n, make([]float64, n), true); ok {
				t.Fatal("missed overlap in the last row")
			}
		}
	}
}
