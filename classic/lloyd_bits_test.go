package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestBinaryLloydOrdered(t *testing.T) {
	rng := rand.New(rand.NewPCG(563, 732))
	for _, shape := range [][3]int{{257, 64, 2}, {257, 65, 7}, {521, 129, 9}, {263, 257, 17}, {257, 67, 96}, {257, 4096, 3}} {
		n, d, k := shape[0], shape[1], shape[2]
		for _, repeat := range []bool{false, true} {
			x := gmmRows(n, d)
			rate := 24
			if repeat {
				rate = 2
			}
			for i, row := range x {
				if repeat && i >= 21 {
					copy(row, x[rng.IntN(21)])
					continue
				}
				if i == 0 {
					continue
				}
				for j := range row {
					if rng.IntN(rate) == 0 {
						row[j] = 1
					}
				}
				row[d-1] = 1
			}
			init := copyMatrix(x[:k])
			// Include a tie and a fractional center, and leave one cluster empty.
			copy(init[1], init[0])
			if k > 2 {
				init[2][d-1] = .5
			}
			p := newBinaryLloyd(x, init)
			if p == nil || (p.owner != nil) != repeat {
				t.Fatalf("missed path shape=%v repeat=%v", shape, repeat)
			}
			for _, steps := range []int{1, 2, 7} {
				want, labels := exhaustiveLloyd(x, init, steps)
				got, actual, err := KMeans(x, init, steps)
				if err != nil || !slices.Equal(labels, actual) {
					t.Fatalf("shape=%v repeat=%v steps=%d labels differ: %v", shape, repeat, steps, err)
				}
				for c, row := range got {
					if !slices.Equal(row, want[c]) {
						t.Fatalf("shape=%v repeat=%v steps=%d center %d", shape, repeat, steps, c)
					}
				}
			}
		}
	}
}

func TestBinaryLloydGuards(t *testing.T) {
	x := gmmRows(517, 129)
	init := gmmRows(2, 129)
	for _, v := range []float64{math.NaN(), math.Inf(1), -1, 2, math.SmallestNonzeroFloat64, .5} {
		x[401][128] = v
		if newBinaryLloyd(x, init) != nil {
			t.Fatalf("accepted nonbinary input %g", v)
		}
	}
	x[401][128] = 1
	init[0][0] = math.NaN()
	if newBinaryLloyd(x, init) != nil {
		t.Fatal("accepted NaN center")
	}
	init[0][0] = 0
	if newBinaryLloyd(x, init) == nil {
		t.Fatal("rejected binary rows")
	}
	// Distinct codes with identical 64-bit fingerprints must fall back.
	for _, row := range x {
		for i := range 64 {
			row[i] = 1
		}
	}
	const mul = uint64(0x9e3779b97f4a7c15)
	a := ^uint64(0)
	b := a - 1
	diff := a*mul ^ b*mul
	x[1][0] = 0
	for i := range 64 {
		x[1][64+i] = float64(diff >> i & 1)
	}
	if newBinaryLloyd(x, init) != nil {
		t.Fatal("merged colliding rows")
	}
}
