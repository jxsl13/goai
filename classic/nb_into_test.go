package classic

import (
	"math"
	"slices"
	"sync"
	"testing"
)

func BenchmarkNBInto(b *testing.B) {
	for _, tc := range nbCases {
		x, y, q := tc.data()
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		labels := make([]int, len(q))
		scores := make([]float64, len(q)*tc.k)
		b.Run(tc.name+"/labels", func(b *testing.B) {
			for b.Loop() {
				if err := m.PredictInto(labels, q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/joint", func(b *testing.B) {
			for b.Loop() {
				if err := m.JointLogLikelihoodInto(scores, q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if err := m.PredictProbaInto(scores, q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestGaussianNBInto(t *testing.T) {
	for _, tc := range append(slices.Clone(nbCases), nbCase{"unaligned", 193, 129, 24, 35}, nbCase{"limit", 193, 1024, 24, 33}, nbCase{"fallback", 193, 1025, 24, 33}) {
		t.Run(tc.name, func(t *testing.T) {
			x, y, q := tc.data()
			m := NewGaussianNB()
			if err := m.Fit(x, y); err != nil {
				t.Fatal(err)
			}
			for _, n := range []int{0, 1, min(3, len(q)), len(q)} {
				checkNBInto(t, m, q[:n])
			}
		})
	}
}

func checkNBInto(t *testing.T, m *GaussianNB, x [][]float64) {
	t.Helper()
	n, k := len(x), len(m.classes)
	labels := make([]int, n+2)
	out := make([]float64, n*k+2)
	labels[0], labels[n+1] = 101, 102
	out[0], out[n*k+1] = 201, 202
	if err := m.PredictInto(labels[1:n+1], x); err != nil {
		t.Fatal(err)
	}
	for mode, run := range []func([]float64, [][]float64) error{m.JointLogLikelihoodInto, m.PredictProbaInto} {
		dst := out[1 : n*k+1]
		if err := run(dst, x); err != nil {
			t.Fatal(err)
		}
		for i, row := range x {
			want := m.jointRow(row)
			if mode == 1 {
				nbNormalize(want)
			}
			for j, v := range want {
				got := dst[i*k+j]
				if math.Float64bits(v) != math.Float64bits(got) && !(math.IsNaN(v) && math.IsNaN(got)) {
					t.Fatalf("mode=%d row=%d col=%d got %g want %g", mode, i, j, got, v)
				}
			}
			if labels[1+i] != m.jointArgmax(row) {
				t.Fatalf("row=%d wrong label", i)
			}
		}
		if labels[0] != 101 || labels[n+1] != 102 || out[0] != 201 || out[n*k+1] != 202 {
			t.Fatal("destination overrun")
		}
	}
}

func TestGaussianNBIntoErrors(t *testing.T) {
	m := NewGaussianNB()
	x, y, q := (nbCase{"invalid", 32, 4, 3, 7}).data()
	if m.PredictInto(nil, nil) == nil || m.PredictProbaInto(nil, nil) == nil || m.JointLogLikelihoodInto(nil, nil) == nil {
		t.Fatal("accepted unfitted model")
	}
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	labels := make([]int, len(q)+1)
	scores := make([]float64, len(q)*3+1)
	for i := range labels {
		labels[i] = 101
	}
	for i := range scores {
		scores[i] = 102
	}
	for _, delta := range []int{1, -1, 0} {
		if delta == 0 {
			q[len(q)-1] = q[len(q)-1][:3]
		}
		dst := scores[:len(q)*3+delta]
		if m.PredictInto(labels[:len(q)+delta], q) == nil || m.PredictProbaInto(dst, q) == nil || m.JointLogLikelihoodInto(dst, q) == nil {
			t.Fatalf("accepted invalid input delta=%d", delta)
		}
		if slices.Min(labels) != 101 || slices.Max(labels) != 101 || slices.Min(scores) != 102 || slices.Max(scores) != 102 {
			t.Fatal("wrote destination before returning error")
		}
	}
}

func TestNBHalfSafeLimits(t *testing.T) {
	x, y, q := (nbCase{"limits", 193, 16, 24, 33}).data()
	m := NewGaussianNB()
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	for _, v := range []float64{0, math.Copysign(0, -1), 0x1p-450, -0x1p510} {
		if !nbHalfSafeValues([]float64{v}) {
			t.Fatalf("rejected %g", v)
		}
		q[1][0] = v
		checkNBInto(t, m, q)
	}
	for _, v := range []float64{math.SmallestNonzeroFloat64, math.Nextafter(0x1p-450, 0), math.Nextafter(0x1p510, math.Inf(1)), math.MaxFloat64, math.Inf(-1), math.NaN()} {
		if nbHalfSafeValues([]float64{v}) {
			t.Fatalf("accepted %g", v)
		}
		q[1][0] = v
		checkNBInto(t, m, q)
	}
}

// Exercise overlapping calls on the same fitted parameters, both
// packing buffer sizes, odd feature tails and incomplete row groups.
func TestGaussianNBConcurrentTiles(t *testing.T) {
	for _, d := range []int{9, 127, 128, 129, 257} {
		tc := nbCase{"shared", 131, d, 25, 547}
		x, y, q := tc.data()
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		expected := make([]float64, 0, len(q)*tc.k)
		for _, row := range q {
			expected = append(expected, m.jointRow(row)...)
		}
		var wg sync.WaitGroup
		for j := range 5 {
			wg.Go(func() {
				query := q[j:]
				out := make([]float64, len(query)*tc.k)
				if err := m.JointLogLikelihoodInto(out, query); err != nil || !slices.Equal(out, expected[j*tc.k:]) {
					t.Errorf("d=%d offset=%d score mismatch, err=%v", d, j, err)
				}
			})
		}
		wg.Wait()
	}
}
