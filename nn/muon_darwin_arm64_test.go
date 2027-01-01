package nn

import (
	"math"
	"math/rand"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
)

// Use the independent ordered dot-product implementation to check
// both orientations and the boundaries of each dispatch decision.
func TestMuonRank16Iteration(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, n := range []int{255, 256, 257, 260, 288, 1024, 4096} {
		for _, shape := range [][2]int{{16, n}, {n, 16}} {
			x := randMat(rng, shape[0], shape[1])
			want := newtonSchulz5Ref(x, shape[0], shape[1], 5)
			got := newtonSchulz5(x, shape[0], shape[1], 5)
			for i, v := range want {
				if math.Float64bits(got[i]) != math.Float64bits(v) {
					t.Fatalf("shape %v [%d] got %x want %x", shape, i, got[i], v)
				}
			}
		}
	}
}

func TestMuonRank16Replay(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires AMX")
	}
	const n = 256
	aligned := func(size int) []float64 { return alignAMXPanel(make([]float64, size+31))[:size] }
	panel, b, x, out := aligned(256), aligned(256), aligned(n*16), aligned(n*16)
	for i := range x {
		x[i] = float64(i + 1)
	}
	for i := range 16 {
		b[i*16+i] = 1
	}
	if !muonApply16(out, b, x, panel, 16, n, 2) {
		t.Fatal("aligned product declined")
	}
	for i, v := range x {
		if v != 3*float64(i+1) {
			t.Fatalf("updated weight %d = %g", i, v)
		}
	}
	b[255] = math.NaN()
	if muonApply16(out, b, x, panel, 16, n, 2) {
		t.Fatal("expected NaN replay")
	}
	for i, v := range x {
		if v != 3*float64(i+1) {
			t.Fatalf("partial update at %d before replay", i)
		}
	}
	if muonGram16(panel, x[1:], 16, n-1) {
		t.Fatal("short panel accepted")
	}
	unaligned := aligned(n*16 + 1)[1:]
	if muonGram16(panel, unaligned, 16, n) || muonApply16(out, b, unaligned, panel, 16, n, 2) {
		t.Fatal("unaligned panel accepted")
	}
	x[len(x)-1] = math.NaN()
	if muonGram16(panel, x, 16, n) {
		t.Fatal("expected NaN Gram replay")
	}
}

// Exercise multiple block pairs, an odd panel count and both
// orientations against an independent ordered dot-product loop.
func TestMuonWideIteration(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires AMX")
	}
	rng := rand.New(rand.NewSource(711))
	for _, shape := range [][2]int{{64, 96}, {160, 96}, {128, 160}, {256, 128}} {
		x := randMat(rng, shape[0], shape[1])
		want := newtonSchulz5Ref(x, shape[0], shape[1], 3)
		got := newtonSchulz5(x, shape[0], shape[1], 3)
		for i, v := range want {
			if math.Float64bits(got[i]) != math.Float64bits(v) {
				t.Fatalf("shape %v [%d] got %x want %x", shape, i, got[i], v)
			}
		}
	}
}

// Rows have disjoint support, so both products are diagonal. Check
// all entries after using a worker count that need not divide the panels.
func TestMuonWideParallel(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires AMX")
	}
	const r, n = 544, 608
	aligned := func(size int) []float64 { return alignAMXPanel(make([]float64, size+31))[:size] }
	gram, bm, x, bx := aligned(r*r), aligned(r*r), aligned(r*n), aligned(r*n)
	// Sample every off-diagonal tile against a direct dot product.
	for i := range x {
		x[i] = math.Sin(float64(i) * .07)
	}
	muonGramWide(gram, x, bx, r, n)
	for i := 3; i < r; i += 32 {
		for j := 17; j < r; j += 32 {
			var want float64
			for f := range n {
				want = math.FMA(x[i*n+f], x[j*n+f], want)
			}
			if got := gram[i*r+j]; math.Float64bits(got) != math.Float64bits(want) {
				t.Fatalf("gram [%d,%d] got %x want %x", i, j, got, want)
			}
		}
	}
	clear(x)
	for i := range r {
		x[i*n+i] = float64(i%13 + 1)
	}
	for _, buf := range [][]float64{gram, bm, bx} {
		for i := range buf {
			buf[i] = math.NaN()
		}
	}
	if !muonWideStep(x, gram, bm, bx, r, n, 2, 3, 4) {
		t.Fatal("aligned product declined")
	}
	for i, v := range x {
		var want float64
		if i/n == i%n {
			z := float64((i/n)%13 + 1)
			want = 2*z + (3*z*z+4*z*z*z*z)*z
		}
		if v != want {
			t.Fatalf("index %d got %g want %g", i, v, want)
		}
	}
	x[len(x)-1] = math.NaN()
	prev := append([]float64(nil), x...)
	if muonWideStep(x, gram, bm, bx, r, n, 2, 3, 4) {
		t.Fatal("NaN should cause replay")
	}
	for i, v := range x {
		if math.Float64bits(v) != math.Float64bits(prev[i]) {
			t.Fatalf("input changed at %d before replay", i)
		}
	}
}
