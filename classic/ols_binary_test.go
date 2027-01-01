package classic

import (
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestOLSIntersection(t *testing.T) {
	rng := rand.New(rand.NewPCG(81, 76))
	for _, groups := range []int{1, 2, 7, 31, 32, 62, 63, 131} {
		a, b := make([]uint64, 8*groups), make([]uint64, 8*groups)
		for i := range a {
			a[i], b[i] = ^uint64(0), ^uint64(0)
		}
		if got := olsIntersection(a, b); got != 512*groups {
			t.Fatalf("groups %d saturated count %d", groups, got)
		}
		want := 0
		for i := range a {
			a[i], b[i] = rng.Uint64(), rng.Uint64()
			want += bits.OnesCount64(a[i] & b[i])
		}
		if got := olsIntersection(a, b); got != want {
			t.Fatalf("groups %d got %d want %d", groups, got, want)
		}
	}
}

func TestOLSBinaryGram(t *testing.T) {
	for _, d := range []int{64, 65, 127, 129, 192, 257} {
		n := 513 + d%17
		x, y, _ := (olsCase{"flags", n, d, 0, false}).data()
		x[5][1] = math.Copysign(0, -1)
		for i := range x {
			x[i][0] = 1
		}
		y[0], y[1], y[2] = 1e20, 1, -1e20
		stride := (d + 5) &^ 3
		data := make([]float64, (d+2)*stride)
		columns := olsColumns(x, y, d)
		if columns == nil {
			t.Fatal("missing binary path")
		}
		binaryOLS(columns, y, d, stride, data)
		want := make([]float64, len(data))
		for i, r := range x {
			for j, v := range r {
				for k, w := range r[:j+1] {
					want[j*stride+k] += v * w
				}
				want[d*stride+j] += v
				want[(d+1)*stride+j] += v * y[i]
			}
			want[(d+1)*stride+d] += y[i]
		}
		want[d*stride+d] = float64(n)
		if !slices.Equal(data, want) {
			t.Fatalf("Gram or RHS mismatch for d=%d", d)
		}
		x[23][d-1] = math.Nextafter(1, 0)
		if olsColumns(x, y, d) != nil {
			t.Fatal("accepted nonbinary input")
		}
		x[23][d-1] = 0
		y[n-1] = math.Inf(1)
		if olsColumns(x, y, d) != nil {
			t.Fatal("accepted infinite target")
		}
	}
}

func TestOLSGramStride(t *testing.T) {
	for _, n := range []int{48, 49, 65, 127, 192, 257} {
		stride := n + 3
		data := make([]float64, n*stride)
		a, ref := make([][]float64, n), make([][]float64, n)
		b := make([]float64, n)
		for i := range a {
			a[i] = data[i*stride:][:n:n]
			for j := 0; j < i; j++ {
				a[i][j] = math.Sin(float64(i + j))
			}
			a[i][i] = float64(n)
			b[i] = float64(i % 13)
			ref[i] = slices.Clone(a[i])
		}
		want, got := slices.Clone(b), slices.Clone(b)
		if err := cholSolveTo(ref, want, ref, want); err != nil {
			t.Fatal(err)
		}
		if err := solveGram(a, got, got, stride); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(want, got) {
			t.Fatalf("in-place solve mismatch n=%d", n)
		}
	}
}

func TestOLSColumnPadding(t *testing.T) {
	for _, d := range []int{193, 4095, 4096} {
		const n = 521
		x := gmmRows(n, d)
		for i, r := range x {
			r[(i*73)%d] = 1
			r[d-1] = 1
		}
		cols := olsColumns(x, make([]float64, n), d)
		const pitch = 16
		if len(cols) != pitch*d {
			t.Fatalf("d=%d missing padded columns", d)
		}
		for f := range d {
			for i := range pitch * 64 {
				got := cols[f*pitch+i/64] >> uint(i%64) & 1
				if (got == 1) != (i < n && x[i][f] == 1) {
					t.Fatalf("d=%d f=%d row=%d", d, f, i)
				}
			}
		}
	}
}
