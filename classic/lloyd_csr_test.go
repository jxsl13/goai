package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestKMeansCSRExhaustive(t *testing.T) {
	rng := rand.New(rand.NewPCG(231, 512))
	for _, shape := range [][3]int{{7, 3, 1}, {13, 5, 2}, {51, 37, 8}, {259, 97, 9}, {263, 128, 16}, {321, 159, 31}, {257, 129, 97}, {260, 128, 104}} {
		n, d, k := shape[0], shape[1], shape[2]
		x := gmmRows(n, d)
		for i, row := range x {
			if i%19 == 0 {
				continue
			}
			for range 8 {
				row[rng.IntN(d)] = rng.NormFloat64()
			}
		}
		init := copyMatrix(x[:k])
		if k >= 3 {
			copy(init[2], init[1])
		}
		input := olsCSR(x)
		for _, steps := range []int{0, 1, 2, 9} {
			want, labels := exhaustiveLloyd(x, init, steps)
			got, actual, err := KMeansCSR(input, init, steps)
			if err != nil || !slices.Equal(actual, labels) {
				t.Fatalf("shape %v steps=%d labels differ: %v", shape, steps, err)
			}
			for c, row := range got {
				if !slices.Equal(row, want[c]) {
					t.Fatalf("shape %v steps=%d center %d", shape, steps, c)
				}
			}
			if d >= 96 {
				dense, ids, err := KMeans(x, init, steps)
				if err != nil || !slices.Equal(ids, labels) {
					t.Fatalf("automatic shape %v steps=%d: %v", shape, steps, err)
				}
				for c, row := range dense {
					if !slices.Equal(row, want[c]) {
						t.Fatalf("automatic shape %v steps=%d center %d", shape, steps, c)
					}
				}
			}
			got[0][0] = 42
			if init[0][0] != 0 {
				t.Fatal("modified initialization")
			}
		}
	}
}

func TestKMeansCSRBoundaries(t *testing.T) {
	// Exercise an explicit zero and a feature index wider than uint16.
	const d = 65539
	x := CSR{Cols: d, RowPtr: []int{0, 0, 2, 3, 4}, ColInd: []int{0, d - 1, d - 1, d - 1}, Values: []float64{math.Copysign(0, -1), -2, 2, 4}}
	init := gmmRows(3, d)
	init[0][d-1], init[1][d-1], init[2][d-1] = -2, 2, 2
	c, labels, err := KMeansCSR(x, init, 1)
	if err != nil || !slices.Equal(labels, []int{0, 0, 1, 1}) || c[0][d-1] != -1 || c[1][d-1] != 3 || c[2][d-1] != 2 {
		t.Fatalf("tie or empty cluster: %v %v", labels, err)
	}
	init[0][0] = math.Inf(1)
	if _, _, err := KMeansCSR(x, init, 1); err == nil {
		t.Fatal("accepted infinite center")
	}
	if _, _, err := KMeansCSR(x, [][]float64{{1}}, 1); err == nil {
		t.Fatal("accepted short center")
	}
	x.ColInd[1] = d
	if _, _, err := KMeansCSR(x, init[1:], 1); err == nil {
		t.Fatal("accepted invalid index")
	}
}

func TestKMeansSparseFallback(t *testing.T) {
	x := gmmRows(257, 128)
	init := gmmRows(5, 128)
	for _, v := range []float64{math.NaN(), math.Inf(-1), math.MaxFloat64} {
		x[255][127] = v
		if lloydCompress(x, init) != nil {
			t.Fatal("accepted unsafe row")
		}
	}
	clear(x[255])
	for i := range 33 {
		x[255][i] = 1
	}
	if lloydCompress(x, init) != nil {
		t.Fatal("accepted overfull row")
	}
}

func TestExportLloydCSR(t *testing.T) {
	exportLloydCases(t, sparseLloydCases, func(x, init [][]float64, steps int) ([][]float64, []int, error) {
		return KMeansCSR(olsCSR(x), init, steps)
	})
}

func BenchmarkLloydCSR(b *testing.B) {
	for _, tc := range sparseLloydCases {
		x, init := tc.data()
		rows := olsCSR(x)
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if _, _, err := KMeansCSR(rows, init, tc.steps); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestLloydCSRUpdateChunks(t *testing.T) {
	// Cross both chunk limits. Exercise empty rows, all four tails,
	// a stable cluster and nonassociative sums at the boundaries.
	const n, d = 32779, 23
	x := CSR{Cols: d, RowPtr: make([]int, n+1)}
	labels := make([]int, n)
	p := indexedLloyd{csr: &x, prior: make([]int, n), changed: make([]bool, 3)}
	want := make([]float64, 3*d)
	counts := []int{0, 0, 0}
	for i := range labels {
		c := i % 3
		labels[i] = c
		p.prior[i] = -1
		for j := 0; j < i%d; j++ {
			v := []float64{1e16, .5, -1e16, 2}[(i+j)%4]
			x.ColInd = append(x.ColInd, j)
			x.Values = append(x.Values, v)
			want[c*d+j] += v
		}
		x.RowPtr[i+1] = len(x.Values)
	}
	sums := make([]float64, 3*d)
	for round := range 2 {
		if round == 1 {
			labels[0] = 1
			// Move a second, nonempty row, leaving cluster two untouched.
			labels[3] = 1
			clear(want)
			for i, c := range labels {
				for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
					want[c*d+x.ColInd[j]] += x.Values[j]
				}
			}
		}
		p.update(labels, counts, sums, d)
		expected := make([]int, 3)
		for _, c := range labels {
			expected[c]++
		}
		if !slices.Equal(counts, expected) || !slices.Equal(sums, want) {
			t.Fatalf("round %d: counts %v, want %v or ordered sums differed", round, counts, expected)
		}
	}
}

func TestLloydCSRWideUpdate(t *testing.T) {
	// An oversized row between small rows must be counted exactly once.
	const d = 1<<18 + 1
	x := CSR{Cols: d, RowPtr: []int{0, 1, d + 1, d + 2}, ColInd: make([]int, d+2), Values: make([]float64, d+2)}
	x.Values[0], x.Values[d+1] = 2, 3
	for j := range d {
		x.ColInd[j+1] = j
		x.Values[j+1] = .5
	}
	p := indexedLloyd{csr: &x, prior: []int{-1, -1, -1}, changed: make([]bool, 2)}
	sums := make([]float64, 2*d)
	counts := make([]int, 2)
	p.update([]int{0, 1, 0}, counts, sums, d)
	if counts[0] != 2 || counts[1] != 1 || sums[0] != 5 {
		t.Fatalf("counts %v, first sum %g", counts, sums[0])
	}
	for j, v := range sums[d:] {
		if v != .5 {
			t.Fatalf("sum %d = %g", j, v)
		}
	}
}
