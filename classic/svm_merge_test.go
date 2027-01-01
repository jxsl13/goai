package classic

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestSVCSparseMergeOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 993))
	for _, width := range []int{1, 2, 7, 16, 31, 32, 33} {
		const n = 1049
		x := CSR{Cols: math.MaxInt, RowPtr: make([]int, n+1)}
		for i := range n {
			count := width
			if i%3 == 0 {
				count = i % (width + 1)
			}
			for j := range count {
				c := j*3 + i%3
				if j == count-1 && i%5 == 1 {
					c = math.MaxInt - 1
				}
				x.ColInd = append(x.ColInd, c)
				x.Values = append(x.Values, math.Ldexp(rng.NormFloat64(), rng.IntN(1000)-500))
			}
			x.RowPtr[i+1] = len(x.Values)
		}
		p := newSVCMerge(&x)
		for _, idx := range []int{0, 1, 2, 3, 7, 24, 51} {
			q := x.row(idx)
			for _, size := range []int{7, 8, 9, 15, 16, 17, 1023, 1024, 1025, 1046} {
				dst := make([]float64, size+2)
				for i := range dst {
					dst[i] = -1
				}
				done := p.distances(dst[1:1+size], q, 3)
				if width <= svcMergeWidth && done != size&^7 {
					t.Fatalf("width=%d size=%d done=%d", width, size, done)
				}
				for i := range size {
					r := x.row(3 + i)
					want := csrDistance(q, r, false, math.Inf(1))
					got := svcMergeDistance(q, r)
					if math.Float64bits(got) != math.Float64bits(want) || i < done && math.Float64bits(dst[i+1]) != math.Float64bits(want) {
						t.Fatalf("width=%d query=%d i=%d got %g packed %g want %g", width, idx, i, got, dst[i+1], want)
					}
				}
				if dst[0] != -1 {
					t.Fatal("overwrote leading sentinel")
				}
				for _, v := range dst[1+done:] {
					if v != -1 {
						t.Fatal("overwrote tail")
					}
				}
			}
		}
	}
}

func TestSVCSparseMergeFallback(t *testing.T) {
	x := CSR{Cols: 100, RowPtr: make([]int, 34)}
	for j := range 32 {
		x.ColInd = append(x.ColInd, j)
		x.Values = append(x.Values, 1)
	}
	x.RowPtr[33] = 32
	p := newSVCMerge(&x)
	if p.distances(make([]float64, 32), x.row(32), 0) != 0 {
		t.Fatal("excess padding")
	}
	for i := range 33 {
		x.RowPtr[i] = i
	}
	p = newSVCMerge(&x)
	if p.distances(make([]float64, 32), csrRow{make([]int, 33), make([]float64, 33)}, 0) != 0 {
		t.Fatal("oversized query")
	}
}
