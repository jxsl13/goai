package classic

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/simd"
)

func TestGMMEvaluateInto(t *testing.T) {
	for _, cov := range []GMMCovariance{GMMDiag, GMMFull} {
		for _, k := range []int{1, 2, 3, 4, 9, 16} {
			tc := mixtureCase{"", 257, 13, k, 1027, cov, .3}
			x, q := tc.data()
			m := NewGaussianMixture(WithGMMComponents(k), WithGMMCovariance(cov), WithGMMMaxIter(1))
			if err := m.Fit(x); err != nil {
				t.Fatal(err)
			}
			for _, n := range []int{0, 1, 7, 8, 17, 1027} {
				if k > 1 {
					m.Weights[0], m.Weights[1] = m.Weights[1], m.Weights[0]
				}
				scores, err := m.ScoreSamples(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				probabilities, err := m.PredictProba(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				labels, err := m.Predict(q[:n])
				if err != nil {
					t.Fatal(err)
				}
				for mask := range 8 {
					var s, p []float64
					var l []int
					if mask&1 != 0 {
						s = make([]float64, n)
					}
					if mask&2 != 0 {
						p = make([]float64, n*k)
					}
					if mask&4 != 0 {
						l = make([]int, n)
						for i := range l {
							l[i] = -1
						}
					}
					for i := range p {
						p[i] = math.NaN()
					}
					if err := m.EvaluateInto(s, p, l, q[:n]); err != nil {
						t.Fatal(err)
					}
					for i := range n {
						if s != nil && s[i] != scores[i] || l != nil && l[i] != labels[i] || p != nil && !slices.Equal(p[i*k:][:k], probabilities[i]) {
							t.Fatalf("cov=%v k=%d n=%d mask=%d row=%d", cov, k, n, mask, i)
						}
					}
				}
			}
		}
	}
}

func TestGMMIntoValidation(t *testing.T) {
	m := NewGaussianMixture(WithGMMComponents(2))
	if m.EvaluateInto(nil, nil, nil, nil) == nil {
		t.Fatal("unfitted")
	}
	x := [][]float64{{0}, {1}, {8}, {9}}
	if err := m.Fit(x); err != nil {
		t.Fatal(err)
	}
	s, p, l := []float64{1, 2}, []float64{3, 4, 5, 6}, []int{7, 8}
	if m.EvaluateInto(s, p, l, [][]float64{{1}, nil}) == nil ||
		m.EvaluateInto(s[:1], p, l, x[:2]) == nil ||
		m.EvaluateInto(s, p[:3], l, x[:2]) == nil ||
		m.EvaluateInto(s, p, l[:1], x[:2]) == nil {
		t.Fatal("accepted invalid shape")
	}
	if !slices.Equal(s, []float64{1, 2}) || !slices.Equal(p, []float64{3, 4, 5, 6}) || !slices.Equal(l, []int{7, 8}) {
		t.Fatal("invalid call changed outputs")
	}
	// Make both weighted components identical to test first-maximum ties.
	m.Weights[0], m.Weights[1] = .5, .5
	m.Means[1] = m.Means[0]
	m.invCov[1] = m.invCov[0]
	m.logDetHalf[1] = m.logDetHalf[0]
	if err := m.EvaluateInto(s, p, l, x[:2]); err != nil || l[0] != 0 || l[1] != 0 || p[0] != .5 || p[3] != .5 {
		t.Fatalf("tie %v %v %v", p, l, err)
	}
}

func BenchmarkMixtureCombined(b *testing.B) {
	for _, tc := range mixtureCases {
		x, q := tc.data()
		m := tc.model()
		if err := m.Fit(x); err != nil {
			b.Fatal(err)
		}
		s, p, l := make([]float64, len(q)), make([]float64, len(q)*tc.k), make([]int, len(q))
		b.Run(tc.name+"/reuse", func(b *testing.B) {
			for b.Loop() {
				if err := m.EvaluateInto(s, p, l, q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/allocate", func(b *testing.B) {
			for b.Loop() {
				if err := m.EvaluateInto(make([]float64, len(s)), make([]float64, len(p)), make([]int, len(l)), q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestGMMExpUnderflow(t *testing.T) {
	for _, v := range []float64{-745, -746, -747, math.Inf(-1), math.NaN()} {
		src := []float64{-1000, 0, -1, -2, -3, v, -744, -800}
		dst := make([]float64, len(src))
		got := gmmExpSum(dst, src, 0)
		ref := make([]float64, len(src))
		want := simd.ExpSumF64(ref, src, 0)
		for i, a := range src {
			e := ref[i]
			if !(dst[i] == e || math.IsNaN(dst[i]) && math.IsNaN(e)) {
				t.Fatalf("exp(%g)=%g want %g", a, dst[i], e)
			}

		}
		if !(got == want || math.IsNaN(got) && math.IsNaN(want)) {
			t.Fatalf("sum %g want %g", got, want)
		}
	}
}
