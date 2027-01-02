package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Check every returned index and rounded distance, including cases where
// a norm-based estimate loses the whole residual to cancellation.
func TestKNNCSRBoundRanks(t *testing.T) {
	const n, d = 257, 257
	rng := rand.New(rand.NewPCG(719, 144))
	var s knnScratch
	for _, scale := range []float64{math.SmallestNonzeroFloat64, 0x1p-525, 1e-120, 1, 1e110, 1e153, 1e154, 1e280} {
		x := gmmRows(n, d)
		for i, row := range x {
			for j := range 5 {
				row[(i*7+37*j)%d] = scale * (1 + .1*rng.Float64())
			}
			if i%7 == 0 {
				row[(i*7)%d] *= -1
			}
		}
		for i := 1; i < 15; i++ {
			copy(x[i], x[0])
			if i%3 != 0 {
				x[i][0] = math.Nextafter(x[i][0], math.Inf(1))
			}
		}
		a := olsCSR(x)
		for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
			for _, k := range []int{1, 5, 17, 64, n} {
				cfg := knnConfig{k: k, metric: metric}
				p := newCSRNeighbors(a, cfg).sparse
				if scale == 1 && p.posted == nil {
					t.Fatal("missing value index")
				}
				s.generation = math.MaxUint32 - 2
				for i := range 21 {
					q := slices.Clone(x[i])
					switch i % 5 {
					case 1:
						q[0] = math.Nextafter(q[0], math.Inf(-1))
					case 2:
						q[23] = scale
					case 3:
						clear(q)
					case 4:
						for j := range 33 {
							q[j] = scale
						}
					}
					query := olsCSR([][]float64{q})
					got, want := p.nearest(query.row(0), &s), nearest(x, q, cfg)
					if !slices.Equal(got, want) {
						t.Fatalf("scale=%g metric=%d k=%d i=%d got %v want %v", scale, metric, k, i, got, want)
					}
				}
			}
		}
	}
}

func TestKNNCSRBoundPruning(t *testing.T) {
	const n, d = 512, 160
	x := gmmRows(n, d)
	for i, row := range x {
		row[i%64] = 1 + float64(i)/n
		row[64+i%64] = 1
	}
	a := olsCSR(x)
	for _, metric := range []KNNMetric{KNNManhattan, KNNEuclidean} {
		p := newCSRNeighbors(a, knnConfig{k: 3, metric: metric}).sparse
		if p.posted == nil {
			t.Fatal("missing value index")
		}
		s := knnScratch{marks: make([]uint32, n), generation: 1}
		s.h.reset(3)
		var ids []int
		_, ok := p.filterCandidates(a.row(0), &s, 0, metric == KNNManhattan, func(i int) { ids = append(ids, i) })
		if !ok || !slices.Equal(ids, []int{0, 64, 128}) {
			t.Fatalf("metric %d candidates %v", metric, ids)
		}
	}
}

func TestKNNCSRBoundIndex(t *testing.T) {
	a := CSR{Cols: 512, RowPtr: []int{0}}
	for i := range 256 {
		for j := range 4 {
			a.ColInd = append(a.ColInd, j*128+2*(i%64))
			a.Values = append(a.Values, float64(i+1)+float64(j)/8)
		}
		a.RowPtr = append(a.RowPtr, len(a.Values))
	}
	p := newCSRNeighbors(a, knnConfig{k: 3}).sparse
	ref := indexCSR(a)
	if p.posted == nil || !slices.Equal(p.offsets, ref.offsets) || !slices.Equal(p.ids, ref.ids) {
		t.Fatal("posting order changed")
	}
	for col := range a.Cols {
		for j, i := range p.list(col) {
			if p.posted[p.offsets[col]+j] != a.Values[a.RowPtr[i]+col/128] {
				t.Fatal("misaligned posting")
			}
		}
	}
	// Reuse the same index and scratch across fast and ordinary queries.
	var s knnScratch
	for _, width := range []int{4, 33, 1, 32, 0, 4} {
		q := csrRow{}
		for j := range width {
			q.cols = append(q.cols, 2*j)
			q.vals = append(q.vals, 1e-7*float64(j+1))
		}
		got := p.nearest(q, &s)
		ref := make([]neighbour, 0, len(p.norms))
		for i := range p.norms {
			cost := csrDistance(a.row(i), q, false, math.Inf(1))
			ref = append(ref, neighbour{math.Sqrt(cost), i})
		}
		slices.SortFunc(ref, compareNeighbors)
		if !slices.Equal(got, ref[:3]) {
			t.Fatalf("width=%d got %v want %v", width, got, ref[:3])
		}
	}
	a.Cols = 1 << 30
	if newCSRNeighbors(a, knnConfig{k: 3}).sparse.posted != nil {
		t.Fatal("folded index accepted")
	}
}
