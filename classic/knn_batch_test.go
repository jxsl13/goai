package classic

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

func ExampleKNNClassifier_EvaluateInto() {
	m := NewKNNClassifier(WithKNNK(2))
	if err := m.Fit([][]float64{{0}, {2}, {4}}, []int{2, 7, 7}); err != nil {
		panic(err)
	}
	q := [][]float64{{1}, {3}}
	p, y := make([]float64, len(q)*len(m.Classes())), make([]int, len(q))
	if err := m.EvaluateInto(p, y, q); err != nil {
		panic(err)
	}
	fmt.Println(m.Classes(), p, y)
	// Output: [2 7] [0.5 0.5 0 1] [2 7]
}

func TestKNNBatchOutputs(t *testing.T) {
	for _, tc := range knnBatches {
		t.Run(tc.name, func(t *testing.T) {
			x, y, q := tc.inputs()
			m, _ := tc.models(t, x, y)
			z := olsCSR(q)
			var labels []int
			var rows [][]float64
			var a, b error
			if tc.csr {
				labels, a = m.PredictCSR(z)
				rows, b = m.PredictProbaCSR(z)
			} else {
				labels, a = m.Predict(q)
				rows, b = m.PredictProba(q)
			}
			if a != nil || b != nil {
				t.Fatal(a, b)
			}
			p, l := make([]float64, tc.q*tc.classes), make([]int, tc.q)
			for i := range p {
				p[i] = math.NaN()
			}
			var err error
			if tc.csr {
				err = m.EvaluateCSRInto(p, l, z)
			} else {
				err = m.EvaluateInto(p, l, q)
			}
			if err != nil || !slices.Equal(l, labels) {
				t.Fatalf("combined labels: %v", err)
			}
			for i, row := range rows {
				if cap(row) != len(row) || !slices.Equal(row, p[i*tc.classes:][:tc.classes]) {
					t.Fatalf("probability row %d", i)
				}
			}
		})
	}
}

func TestKNNBatchVotes(t *testing.T) {
	x := gmmRows(153, 4)
	y := make([]int, len(x))
	for i, r := range x {
		r[i%4] = float64(i / 2)
		y[i] = 5 - i
	}
	q := gmmRows(257, 4)
	for i, r := range q {
		r[i%4] = float64(i%13) / 3
	}
	z := olsCSR(q)
	for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
		for _, weights := range []KNNWeights{KNNUniform, KNNDistance} {
			for _, k := range []int{1, 4, 16, 17} {
				m := NewKNNClassifier(WithKNNK(k), WithKNNMetric(metric), WithKNNWeights(weights))
				for _, csr := range []bool{false, true} {
					var err error
					if csr {
						err = m.FitCSR(olsCSR(x), y)
					} else {
						err = m.Fit(x, y)
					}
					if err != nil {
						t.Fatal(err)
					}
					width := len(m.classes)
					want := make([]float64, len(q)*width)
					labels := make([]int, len(q))
					var s knnScratch
					for i, r := range q {
						nb := nearest(x, r, m.cfg)
						row := want[i*width:][:width]
						m.accumulate(row, nb, &s)
						total, best := 0., 0
						for j, v := range row {
							total += v
							if v > row[best] {
								best = j
							}
						}
						labels[i] = m.classes[best]
						for j := range row {
							row[j] /= total
						}
					}
					for mask := range 4 {
						for _, sparse := range []bool{false, true} {
							var p []float64
							var l []int
							if mask&1 != 0 {
								p = make([]float64, len(want))
								for j := range p {
									p[j] = -1
								}
							}
							if mask&2 != 0 {
								l = make([]int, len(q))
							}
							if sparse {
								err = m.EvaluateCSRInto(p, l, z)
							} else {
								err = m.EvaluateInto(p, l, q)
							}
							if err != nil || p != nil && !slices.Equal(p, want) || l != nil && !slices.Equal(l, labels) {
								t.Fatalf("metric=%d weights=%d k=%d CSR fit=%v query=%v mask=%d err=%v", metric, weights, k, csr, sparse, mask, err)
							}
						}
					}
				}
			}
		}
	}
}

func TestKNNBatchValidation(t *testing.T) {
	m := NewKNNClassifier(WithKNNK(1))
	q := [][]float64{{1}, {2}}
	x := olsCSR(q)
	if m.EvaluateInto(nil, nil, q) == nil || m.EvaluateCSRInto(nil, nil, x) == nil {
		t.Fatal("unfitted")
	}
	if err := m.FitCSR(x, []int{4, 5}); err != nil {
		t.Fatal(err)
	}
	p, l := []float64{1, 2, 3, 4}, []int{6, 7}
	bad := olsCSR(q)
	bad.ColInd[1] = 1
	if m.EvaluateCSRInto(p, l, bad) == nil || m.EvaluateInto(p, l, [][]float64{{1}, {math.NaN()}}) == nil ||
		m.EvaluateInto(p[:3], l, q) == nil || m.EvaluateInto(p, l[:1], q) == nil ||
		m.EvaluateCSRInto(p[:3], l, x) == nil || m.EvaluateCSRInto(p, l[:1], x) == nil {
		t.Fatal("invalid input accepted")
	}
	if !slices.Equal(p, []float64{1, 2, 3, 4}) || !slices.Equal(l, []int{6, 7}) {
		t.Fatal("validation changed output")
	}
	if m.EvaluateInto(p[:0], l[:0], nil) != nil || m.EvaluateCSRInto(p[:0], l[:0], CSR{Cols: 1, RowPtr: []int{0}}) != nil {
		t.Fatal("empty queries")
	}
}

func TestKNNBatchCollisions(t *testing.T) {
	// Endpoints are identical. Interior columns, value bits and explicit
	// zeros must all participate in the final equality check.
	x := CSR{Cols: 7, RowPtr: []int{0}}
	for i := range 256 {
		if i%5 != 0 {
			v := 0.
			if i%5 == 1 {
				v = math.Copysign(0, -1)
			}
			if i%5 == 2 {
				v = 1
			}
			x.ColInd = append(x.ColInd, 0, 1+i%2, 6)
			x.Values = append(x.Values, 1, v, 2)
		}
		x.RowPtr = append(x.RowPtr, len(x.Values))
	}
	b := compactKNNRows(x)
	if b == nil {
		t.Fatal("missed repeated queries")
	}
	defer b.release()
	for i, j := range b.index {
		id := b.ids[j]
		if id > i || !equalKNNRows(x.row(i), x.row(id)) {
			t.Fatalf("invalid representative for query %d", i)
		}
	}
	if equalKNNRows(x.row(1), x.row(3)) || equalKNNRows(x.row(2), x.row(4)) || equalKNNRows(x.row(3), x.row(4)) {
		t.Fatal("distinct stored rows compare equal")
	}
}
