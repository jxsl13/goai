package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCholBandMatchesDense(t *testing.T) {
	rng := rand.New(rand.NewPCG(313, 5))
	for _, n := range []int{1, 15, 31, 32, 33, 67, 133, 389} {
		for _, band := range []int{0, 1, 3, 7, 13, 16, 19, 32, 33, 63, n - 1} {
			if band >= n {
				continue
			}
			raw := tensor.New(tensor.F64, tensor.Shape{n + 1, n + 1})
			for i := 1; i <= n; i++ {
				raw.SetF64(float64(band+2), i, i)
				for j := max(1, i-band); j < i; j++ {
					v := rng.Float64() - .5
					raw.SetF64(v, i, j)
					raw.SetF64(v, j, i)
				}
			}
			sub, err := raw.Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err := sub.Slice(1, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err = a.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			got, width, err := cholFactor(a, n, true, false)
			if err != nil || width != band {
				t.Fatalf("n=%d band=%d width=%d err=%v", n, band, width, err)
			}
			ref, _, err := cholFactor(a, n, false, true)
			if err != nil {
				t.Fatal(err)
			}
			l, step := cholLayout(got, n)
			for i := range n {
				for j := max(0, i-band); j <= i; j++ {
					if l[i*step+j] != ref.AtF64(i, j) {
						t.Fatalf("n=%d band=%d factor[%d,%d]", n, band, i, j)
					}
				}
			}
			cols := []int{1, 3, 8, 15, 16, 17, 33}[band%7]
			rhs := tensor.New(tensor.F32, tensor.Shape{cols, n})
			for i := range rhs.Storage().F32() {
				rhs.Storage().F32()[i] = rng.Float32() - .5
			}
			b, err := rhs.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			x, err := CholSolve(a, b)
			if err != nil {
				t.Fatal(err)
			}
			want, err := cholSolve(a, b, n, true)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(x.Storage().F64(), want.Storage().F64()) {
				t.Fatalf("n=%d band=%d cols=%d solve mismatch", n, band, cols)
			}
		}
	}
}

func TestCholBandValidation(t *testing.T) {
	a := tensor.Eye(tensor.F64, 65)
	a.SetF64(1e-14, 57, 1)
	l, err := Cholesky(a)
	if err != nil || l.AtF64(57, 1) != 1e-14 {
		t.Fatalf("lost small lower entry: %v", err)
	}
	a.SetF64(1, 0, 49)
	if _, err := Cholesky(a); err == nil {
		t.Fatal("accepted asymmetric entry outside band")
	}
	b := tensor.New(tensor.F64, tensor.Shape{65})
	b.SetF64(math.Inf(1), 5)
	x, err := CholSolve(tensor.Eye(tensor.F64, 65), b)
	if err != nil || !math.IsNaN(x.AtF64(6)) {
		t.Fatalf("nonfinite propagation changed: %v", err)
	}
}

func TestCholDotRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 21))
	var x [5][131]float64
	for i := range x {
		for j := range x[i] {
			x[i][j] = rng.NormFloat64()
		}
	}
	for n := range 132 {
		a, b, c, d := cholDotRows(x[0][:], x[1][:], x[2][:], x[3][:], x[4][:], n)
		for i, val := range []float64{a, b, c, d} {
			if val != dot4(x[i][:], x[4][:], n) {
				t.Fatalf("row=%d length=%d", i, n)
			}
		}
	}
}

func TestCholPanelMatchesColumnOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(231, 35))
	for _, n := range []int{1, 2, 3, 4, 7, 63, 64, 65, 66, 67, 95, 96, 127, 128, 129, 130, 131, 195, 388} {
		a := make([]float64, n*n)
		for i := range n {
			for j := range i {
				a[i*n+j] = rng.Float64() - .5
			}
			a[i*n+i] = float64(n) + 1
		}
		want := slices.Clone(a)
		for j := range n {
			p := want[j*n:][:j]
			want[j*n+j] = math.Sqrt(want[j*n+j] - dot4(p, p, j))
			for i := j + 1; i < n; i++ {
				want[i*n+j] = (want[i*n+j] - dot4(want[i*n:][:j], p, j)) / want[j*n+j]
			}
		}
		if err := cholDense(a, n); err != nil {
			t.Fatal(err)
		}
		for k, v := range a {
			if math.Float64bits(v) != math.Float64bits(want[k]) {
				t.Fatalf("n=%d (%d,%d) got %g want %g", n, k/n, k%n, v, want[k])
			}
		}
	}
}

func TestCholPanelBadPivot(t *testing.T) {
	const n = 195
	for _, bad := range []int{0, 3, 63, 64, 65, 127, 128, 194} {
		a := make([]float64, n*n)
		for i := range n {
			a[i*n+i] = 1
		}
		a[bad*n+bad] = -1
		err := cholDense(a, n)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("leading minor %d)", bad)) {
			t.Fatalf("pivot=%d err=%v", bad, err)
		}
	}
}

func TestSubtractRowsWidths(t *testing.T) {
	rng := rand.New(rand.NewPCG(33, 75))
	for width := 1; width <= 51; width++ {
		stride := width + 5
		for _, step := range []int{1, 19} {
			for _, count := range []int{1, 7, 8, 33} {
				src, w, dst := make([]float64, stride*count), make([]float64, step*count), make([]float64, width+2)
				for _, data := range [][]float64{src, w, dst} {
					for j := range data {
						data[j] = rng.NormFloat64()
					}
				}
				want := slices.Clone(dst)
				for j := range width {
					for k := range count {
						want[j+1] -= w[k*step] * src[k*stride+j]
					}
				}
				subtractRows(dst[1:width+1], src, w, stride, step, count)
				if !slices.Equal(dst, want) {
					t.Fatalf("width=%d step=%d count=%d", width, step, count)
				}
			}
		}
	}
}

// Feed the dense copy unaligned rows with sentinel padding. Include every
// combination of final two-row and two-column residues around a tile.
func TestCholCopySymmetric(t *testing.T) {
	for _, n := range []int{128, 129, 130, 159, 160, 161, 384, 385, 386, 387} {
		stride := n + 3
		data := make([]float64, n*stride+1)
		src := data[1:]
		for i := range src {
			src[i] = math.NaN()
		}
		want := make([]float64, n*n)
		for i := range n {
			for j := 0; j <= i; j++ {
				v := float64(1 + i*n + j)
				src[i*stride+j], src[j*stride+i] = v, v
				want[i*n+j] = v
			}
		}
		// The fast path must retain the lower entry when the upper one
		// differs by less than the tolerance, including negative zero.
		src[32*stride], src[32] = math.Copysign(0, -1), 0
		want[32*n] = math.Copysign(0, -1)
		src[stride+63] += 1e-10
		dst := make([]float64, n*n+2)
		dst[0], dst[n*n+1] = 31, 41
		if !copySymmetric(dst[1:n*n+1], src, n, stride) {
			t.Fatalf("n=%d rejected tolerance", n)
		}
		for i, v := range want {
			if math.Float64bits(v) != math.Float64bits(dst[i+1]) {
				t.Fatalf("n=%d index %d copy differs", n, i)
			}
		}
		if dst[0] != 31 || dst[n*n+1] != 41 {
			t.Fatal("out-of-range write")
		}
		for _, pos := range []int{33, 62, stride + 32, stride + 63, 31*stride + 63, 32*stride + 65, n - 1, (n-2)*stride + n - 1} {
			old := src[pos]
			src[pos] += 1
			if copySymmetric(dst[1:n*n+1], src, n, stride) {
				t.Fatalf("n=%d missed asymmetric entry %d", n, pos)
			}
			src[pos] = old
		}
	}
}

func TestCholLookahead(t *testing.T) {
	rng := rand.New(rand.NewPCG(563, 92))
	for _, n := range []int{239, 240, 241, 383, 384, 385, 401, 402, 403, 444} {
		a := make([]float64, n*n)
		for i := range n {
			a[i*n+i] = float64(n + 1)
			for j := range i {
				a[i*n+j] = rng.NormFloat64() * .125
			}
		}
		want := slices.Clone(a)
		if err := cholSerial(want, n); err != nil {
			t.Fatal(err)
		}
		if err := cholDense(a, n); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, want) {
			t.Fatalf("n=%d parallel and serial factors differ", n)
		}
	}
}

func TestCholLookaheadErrors(t *testing.T) {
	const n = 401
	a := tensor.Eye(tensor.F64, n)
	a.SetF64(.1, 0, n-1)
	a.SetF64(.1, n-1, 0)
	for _, bad := range []int{39, 40, 41, 79, 80, 81, 238, 239, 240, 356, 399, 400} {
		a.SetF64(-1, bad, bad)
		_, err := Cholesky(a)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("leading minor %d)", bad)) {
			t.Fatalf("bad=%d got %v", bad, err)
		}
		a.SetF64(1, bad, bad)
	}
	a.SetF64(1, 33, 359)
	a.SetF64(1, 1, 397)
	_, err := Cholesky(a)
	if err == nil || !strings.Contains(err.Error(), "A[1,397]") {
		t.Fatalf("wrong first asymmetric entry %v", err)
	}
}
