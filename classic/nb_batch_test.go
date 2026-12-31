package classic

import (
	"math"
	"slices"
	"testing"
)

func TestGaussianNBBatchOrder(t *testing.T) {
	for _, d := range []int{1, 3, 4, 7, 8, 9, 16, 19, 64, 127, 192, 193, 259} {
		tc := nbCase{"parity", 1409, d, 5, 131}
		x, y, q := tc.data()
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		for _, n := range []int{0, 1, 3, 4, 5, 13, 131} {
			labels, err := m.Predict(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			scores, err := m.JointLogLikelihood(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			prob, err := m.PredictProba(q[:n])
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q[:n] {
				want := m.jointRow(row)
				if !slices.Equal(scores[i], want) || labels[i] != m.jointArgmax(row) {
					t.Fatalf("d=%d n=%d row=%d score mismatch", d, n, i)
				}
				if cap(scores[i]) != tc.k || cap(prob[i]) != tc.k {
					t.Fatal("row capacity crosses row boundary")
				}
				high := slices.Max(want)
				var sum float64
				for j, v := range want {
					want[j] = math.Exp(v - high)
					sum += want[j]
				}
				for j, v := range want {
					if prob[i][j] != v/sum {
						t.Fatalf("d=%d n=%d row=%d probability %d", d, n, i, j)
					}
				}
			}
		}
		for c, label := range m.classes {
			for j := range d {
				var mean, variance float64
				count := 0
				for i, r := range x {
					if y[i] == label {
						mean += r[j]
						count++
					}
				}
				mean /= float64(count)
				for i, r := range x {
					if y[i] == label {
						v := r[j] - mean
						variance += v * v
					}
				}
				if m.theta[c][j] != mean || m.sigma[c][j] != variance/float64(count)+m.epsilon {
					t.Fatalf("d=%d class=%d feature=%d statistics differ", d, c, j)
				}
			}
		}
	}
}

func TestGaussianNBBatchTies(t *testing.T) {
	x, _, q := (nbCase{"ties", 20, 17, 2, 21}).data()
	y := make([]int, len(x))
	for i := 0; i < len(x); i += 2 {
		x[i+1] = x[i]
		y[i], y[i+1] = 7, -5
	}
	m := NewGaussianNB()
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	labels, err := m.Predict(q)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range labels {
		if c != -5 {
			t.Fatalf("row %d chose %d", i, c)
		}
	}
}

func TestGaussianNBTileBoundaries(t *testing.T) {
	for _, tc := range []nbCase{
		{"narrow", 91, 7, 3, 32}, {"pair", 91, 8, 2, 17},
		{"odd", 385, 15, 17, 1031}, {"wide", 233, 128, 8, 529},
		{"overflow", 233, 129, 8, 37}, {"many", 1024, 9, 512, 33},
		{"more", 1026, 9, 513, 33},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x, y, q := tc.data()
			m := NewGaussianNB()
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			// Give each row an offset and a different underlying allocation.
			for i, row := range q {
				q[i] = append(make([]float64, i%5), row...)[i%5:]
			}
			for _, n := range []int{15, 16, tc.q} {
				labels, err := m.Predict(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				joint, err := m.JointLogLikelihood(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				prob, err := m.PredictProba(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range q[:n] {
					want := m.jointRow(row)
					if !slices.Equal(joint[i], want) || labels[i] != m.jointArgmax(row) {
						t.Fatalf("row %d of %d scores or label differ", i, n)
					}
					nbNormalize(want)
					if !slices.Equal(prob[i], want) {
						t.Fatalf("row %d of %d probabilities differ", i, n)
					}
				}
			}
			for i, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN(), math.MaxFloat64, math.SmallestNonzeroFloat64} {
				q[i][tc.d-1] = v
			}
			labels, err := m.Predict(q)
			if err != nil {
				t.Fatal(err)
			}
			for i, row := range q {
				if labels[i] != m.jointArgmax(row) {
					t.Fatalf("nonfinite batch label differs at %d", i)
				}
			}
		})
	}
}
