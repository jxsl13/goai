package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Retain the exhaustive division-based scan as an independent oracle.
// Strict comparison also checks feature and threshold tie order.
func exhaustiveHistSplit(b *histBuilder, h []histBin, m int, total float64) histSplit {
	best := histSplit{feature: -1, bin: -1}
	for f, edges := range b.edges {
		var sum float64
		var nl int
		for j := range edges {
			bin := h[f*b.nbins+j]
			sum += bin.sum
			nl += int(bin.cnt)
			nr := m - nl
			if nl < b.minLeaf || nr < b.minLeaf {
				continue
			}
			diff := sum/float64(nl) - (total-sum)/float64(nr)
			gain := float64(nl) * float64(nr) / float64(m) * diff * diff
			if gain > best.gain {
				best = histSplit{f, j, nl, gain}
			}
		}
	}
	return best
}

func TestHistogramSplitScreen(t *testing.T) {
	rng := rand.New(rand.NewPCG(81, 72))
	const d, nb = 12, 64
	b := histBuilder{d: d, nbins: nb, edges: make([][]float64, d), results: make([]histSplit, 3)}
	for f := range b.edges {
		b.edges[f] = make([]float64, nb-1)
	}
	h := make([]histBin, d*nb)
	for trial := range 1024 {
		m := 2 + rng.IntN(20000)
		if trial%8 == 0 {
			m = 1 << 30
		}
		b.minLeaf = 1 + rng.IntN(m/2)
		scale := math.Ldexp(1, []int{-1030, -512, -450, -200, -1, 0, 45, 300, 450, 512, 990}[trial%11])
		mean := rng.NormFloat64() * scale
		total := float64(m) * mean
		for f := range d {
			remaining := m
			for j := range nb {
				count := min(remaining, rng.IntN(1+2*(m/nb)))
				if j == nb-1 {
					count = remaining
				}
				remaining -= count
				sum := float64(count) * mean
				switch trial % 4 {
				case 0:
					sum = math.Nextafter(sum, math.Inf(1))
				case 1:
					sum += rng.NormFloat64() * scale * 1e-12
				case 2:
					sum = rng.NormFloat64() * scale
				}
				h[f*nb+j] = histBin{sum: sum, cnt: int32(count)}
			}
		}
		// Duplicate a feature in a different worker's range.
		copy(h[(d-1)*nb:], h[:nb])
		want := exhaustiveHistSplit(&b, h, m, total)
		if got := b.scanFeatures(h, m, total, 0, d); got != want {
			t.Fatalf("serial trial=%d got=%+v want=%+v", trial, got, want)
		}
		if got := b.bestSplit(h, m, total); got != want {
			t.Fatalf("parallel trial=%d got=%+v want=%+v", trial, got, want)
		}
	}
}

func TestHistogramRootCounts(t *testing.T) {
	const n = 541
	rng := rand.New(rand.NewPCG(9, 43))
	for _, d := range []int{64, 65} {
		x, _, y := ensembleFixture(n, d)
		b := newHistBuilder(x, n, d, 3, 2, 1024)
		local := slices.Clone(b.binned)
		order := rng.Perm(n)
		for _, idx := range [][]int{order[:257], allIndices(n), order, order[:125], allIndices(n)} {
			tree := b.grow(y, idx)
			if tree.root == nil || b.flat != (d == 64) {
				t.Fatalf("d=%d unexpected layout", d)
			}
			b.buildHist(idx, 0)
			want := make([]histBin, d*b.nbins)
			for _, i := range idx {
				for f := range d {
					bin := &want[f*b.nbins+int(local[i*d+f])]
					bin.cnt++
					bin.sum += y[i]
				}
			}
			for j, v := range want {
				got := b.hist[0][j]
				if got.sum != v.sum || got.cnt != v.cnt {
					t.Fatalf("d=%d samples=%d bin=%d got=%+v want=%+v", d, len(idx), j, got, v)
				}
			}
		}
	}
}
