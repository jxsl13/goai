package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/internal/parallel"
)

func pipelineMatrix(n int) []float64 {
	rng := rand.New(rand.NewPCG(45, 99))
	a := make([]float64, n*n)
	for i := range n {
		for j := range i {
			a[i*n+j] = rng.Float64() - .5
		}
		a[i*n+i] = float64(n + 1)
	}
	return a
}

func TestCholPipeline(t *testing.T) {
	for _, n := range []int{224, 225, 226, 227, 239, 240, 241, 383, 513} {
		a := pipelineMatrix(n)
		want := slices.Clone(a)
		if err := cholSerial(want, n); err != nil {
			t.Fatal(err)
		}
		for _, workers := range []int{1, 2, 5, 12} {
			got := slices.Clone(a)
			if err := cholPipeline(got, n, workers, 16); err != nil {
				t.Fatal(err)
			}
			for i, x := range got {
				if math.Float64bits(x) != math.Float64bits(want[i]) {
					t.Fatalf("n=%d workers=%d element=%d got %g want %g", n, workers, i, x, want[i])
				}
			}
		}
	}
}

func TestCholPipelineNested(t *testing.T) {
	// Concurrent callers can occupy every mailbox. Each caller must be
	// able to drain its own panel claims even without a helper.
	const n = 227
	a := pipelineMatrix(n)
	want := slices.Clone(a)
	if err := cholSerial(want, n); err != nil {
		t.Fatal(err)
	}
	parallel.Rows(min(parallel.Workers(), 12), func(lo, hi int) {
		got := slices.Clone(a)
		if err := cholPipeline(got, n, 4, 16); err != nil || !slices.Equal(got, want) {
			t.Errorf("nested worker %d factor mismatch, err=%v", lo, err)
		}
		bad := []int{0, 15, 16, 17, 31, 32, 63, 64, 127, 128, 223, 226}[lo]
		got = slices.Clone(a)
		got[bad*n+bad] = -1
		got[n*n-1] = -1
		err := cholPipeline(got, n, 4, 16)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("leading minor %d)", bad)) {
			t.Errorf("first bad pivot %d got %v", bad, err)
		}
	})
}

func TestCholForward4(t *testing.T) {
	rng := rand.New(rand.NewPCG(37, 111))
	for _, n := range []int{64, 65, 66, 67, 129, 256, 513} {
		a := pipelineMatrix(n)
		want := make([]float64, n)
		for i := range want {
			want[i] = rng.NormFloat64()
		}
		got := slices.Clone(want)
		end := cholForward4(got, a, n)
		if end != n&^3 {
			t.Fatalf("n=%d prefix %d", n, end)
		}
		for i := range end {
			v := want[i]
			for k := range i {
				v -= a[i*n+k] * want[k]
			}
			want[i] = v / a[i*n+i]
		}
		for i, v := range got {
			if math.Float64bits(v) != math.Float64bits(want[i]) {
				t.Fatalf("n=%d row %d got %g want %g", n, i, v, want[i])
			}
		}
	}
}
