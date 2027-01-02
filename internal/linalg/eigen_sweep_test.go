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

func TestEigenSymmetricProductOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(231, 38))
	for size := 1; size <= 81; size++ {
		n := size + 7
		z, u, e := make([]float64, n*n), make([]float64, size), make([]float64, n)
		for i := range z {
			z[i] = math.NaN()
		}
		for i := range u {
			for j := 0; j <= i; j++ {
				z[i*n+j] = rng.NormFloat64()
			}
			u[i] = rng.NormFloat64()
		}
		for _, start := range []int{0, size / 2, size - 1} {
			clear(u[:start])
			clear(e[:start])
			for i := start; i < n; i++ {
				e[i] = math.NaN()
			}
			symmetricProduct(z, n, u, e, start)
			for i, v := range e[:size] {
				var want float64
				for j, x := range u {
					want += z[max(i, j)*n+min(i, j)] * x
				}
				if !(math.Abs(v-want) < 1e-12) {
					t.Fatalf("size=%d start=%d row=%d got %g want %g", size, start, i, v, want)
				}
			}
			for _, v := range e[size:] {
				if !math.IsNaN(v) {
					t.Fatal("overwrote a saved off-diagonal")
				}
			}
		}
	}
}

func TestEigenPanelTails(t *testing.T) {
	rng := rand.New(rand.NewPCG(146, 17))
	for _, n := range []int{96, 97, 111, 113, 257} {
		var tape rotationLog
		for _, count := range []int{0, 1, n - 1, 0, n / 2, 1, 0} {
			tape.sweeps = append(tape.sweeps, sweep{n - 2, len(tape.pairs)})
			for range count {
				s, c := math.Sincos(rng.Float64())
				tape.pairs = append(tape.pairs, rotation{c, s})
			}
		}
		panel := make([]float64, 4*n+2)
		panel[0], panel[len(panel)-1] = 17, 31
		for width := 4; width > 0; width-- {
			order := []int{n - 1, n / 2, 1, 0}
			tape.reversePanel(panel[1:len(panel)-1], order[:width])
			for c := range 4 {
				x := make([]float64, n)
				if c < width {
					x[order[c]] = 1
				}
				tape.reverseColumn(x)
				for i, want := range x {
					if v := panel[1+i*4+c]; !(math.Abs(v-want) < 1e-14) {
						t.Fatalf("n=%d width=%d col=%d row=%d got %g want %g", n, width, c, i, v, want)
					}
				}
			}
			if panel[0] != 17 || panel[len(panel)-1] != 31 {
				t.Fatal("wrote past panel")
			}
		}
	}
}

func TestRankTwoTriangle(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 61))
	for size := 1; size <= 67; size++ {
		n := size + 3
		u, e, z := make([]float64, size), make([]float64, size), make([]float64, n*n)
		for i := range z {
			z[i] = rng.NormFloat64()
		}
		for i := range u {
			u[i], e[i] = rng.NormFloat64(), rng.NormFloat64()
		}
		for _, start := range []int{0, 1, size / 2, size - 1} {
			want := slices.Clone(z)
			for r := start; r < size; r++ {
				for k := 0; k <= r; k++ {
					want[r*n+k] -= float64(u[r]*e[k]) + e[r]*u[k]
				}
			}
			rankTwoTriangle(z, n, u, e, start)
			for i, x := range z {
				if math.Float64bits(x) != math.Float64bits(want[i]) {
					t.Fatalf("size=%d start=%d index=%d got %g want %g", size, start, i, x, want[i])
				}
			}
		}
	}
}

func TestEigenSparseStripReplay(t *testing.T) {
	// Start with differently sized zero suffixes, including a completely
	// empty strip. Check sweeps that skip all pairs, then reach and grow
	// the active region by one, including across flushes.
	const n = 35
	want := make([]float64, n*n)
	for i := range n - 8 {
		want[i*n+i] = 1
	}
	packed := make([]float64, n*n)
	packStrips(want, packed, n, false)
	var tape rotationLog
	for batch := range 3 {
		for _, low := range []int{31, 24, 16, 8, 7, 0, 0, 0} {
			tape.sweeps = append(tape.sweeps, sweep{n - 2, len(tape.pairs)})
			for i := n - 2; i >= low; i-- {
				s, c := math.Sincos(float64(i+1+batch) * .19)
				tape.pairs = append(tape.pairs, rotation{c, s})
				for j := range n {
					a, b := i*n+j, (i+1)*n+j
					x, y := want[a], want[b]
					want[a], want[b] = c*x-s*y, s*x+c*y
				}
			}
		}
		tape.flush(packed, n)
		got := make([]float64, n*n)
		packStrips(got, packed, n, true)
		for i, v := range got {
			if !(math.Abs(v-want[i]) < 1e-13) {
				t.Fatalf("batch %d element %d got %g want %g", batch, i, v, want[i])
			}
		}
	}
}
