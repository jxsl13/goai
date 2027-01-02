package linalg

import (
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestCholForwardBlock(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 99))
	for _, n := range []int{63, 64, 65, 66, 67, 129, 192, 257} {
		factor := pipelineMatrix(n)
		for _, width := range []int{4, 7, 8, 12, 16, 24, 32} {
			cols := width + 5
			out := make([]float64, n*cols)
			for i := range out {
				out[i] = rng.NormFloat64()
			}
			want := slices.Clone(out)
			end := cholForwardBlock(out, factor, n, cols, 2, width+2)
			if n >= 64 && width%8 == 0 && (end > n || end < n-3) {
				t.Fatalf("n=%d width=%d prefix %d", n, width, end)
			}
			for i := range end {
				for j := 2; j < width+2; j++ {
					v := want[i*cols+j]
					for k := range i {
						v -= factor[i*n+k] * want[k*cols+j]
					}
					want[i*cols+j] = v / factor[i*n+i]
				}
			}
			for i, v := range want {
				if math.Float64bits(out[i]) != math.Float64bits(v) {
					t.Fatalf("n=%d width=%d element=%d got %g want %g", n, width, i, out[i], v)
				}
			}
		}
	}
}

func TestCholRHSMirror(t *testing.T) {
	for _, n := range []int{31, 32, 33, 63, 64, 65, 97, 785} {
		l := pipelineMatrix(n)
		orig := slices.Clone(l)
		cholTranspose(l, n)
		for i := range n {
			for j := range n {
				if l[i*n+j] != orig[max(i, j)*n+min(i, j)] {
					t.Fatalf("n=%d at %d,%d", n, i, j)
				}
			}
		}
	}
}

func TestCholRHSConcurrent(t *testing.T) {
	const n = 769
	l := tensor.FromFloat64(tensor.Shape{n, n}, pipelineMatrix(n))
	f := newCholFactor(l, n, n-1)
	copyFactor := *f
	rng := rand.New(rand.NewPCG(563, 92))
	const cols = 32
	raw := tensor.New(tensor.F64, tensor.Shape{cols, n})
	for i := range raw.Storage().F64() {
		raw.Storage().F64()[i] = rng.NormFloat64()
	}
	original := slices.Clone(raw.Storage().F64())
	rhs, err := raw.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	// Each column solved independently reads only the original triangle.
	want := make([]float64, n*cols)
	for j := range cols {
		b := tensor.FromFloat64(tensor.Shape{n}, original[j*n:][:n])
		x, err := f.Solve(b)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Storage().F64() {
			want[i*cols+j] = v
		}
	}
	if l.AtF64(0, 1) != 0 {
		t.Fatal("vector solve prepared the transpose")
	}
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i, width := range []int{32, 25, 24, 8} {
		model := f
		if i%2 == 1 {
			model = &copyFactor
		}
		b, err := rhs.Slice(1, 0, width)
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			<-start
			x, err := model.Solve(b)
			if err != nil {
				t.Error(err)
				return
			}
			for at, v := range x.Storage().F64() {
				if math.Float64bits(v) != math.Float64bits(want[(at/width)*cols+at%width]) {
					t.Errorf("width=%d element=%d", width, at)
					return
				}
			}
		})
	}
	close(start)
	wg.Wait()
	if !slices.Equal(raw.Storage().F64(), original) {
		t.Fatal("modified RHS")
	}
	if l.AtF64(0, 1) != l.AtF64(1, 0) {
		t.Fatal("missing transpose")
	}
}
