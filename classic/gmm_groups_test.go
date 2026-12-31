package classic

import (
	"math"
	"reflect"
	"slices"
	"testing"
)

func TestGMMGroupMoments(t *testing.T) {
	for _, cov := range []GMMCovariance{GMMDiag, GMMFull} {
		for _, d := range []int{9, 24, 33, 64} {
			const n, k = 379, 8
			tc := mixtureCase{"", n, d, k, 0, cov, .5}
			x, _ := tc.data()
			model := func() *GaussianMixture {
				m := NewGaussianMixture(WithGMMComponents(k), WithGMMCovariance(cov), WithGMMMaxIter(0))
				if err := m.Fit(x); err != nil {
					t.Fatal(err)
				}
				return m
			}
			m, want := model(), model()
			groups := newGMMGroups(x, k)
			resp := gmmRows(n, k)
			centered := gmmRows(k, 4*((d+3)&^3))
			labels := make([]int, n)
			for i := range labels {
				labels[i] = i % (k - 1)
			}
			// Start with an empty component, grow to three active components
			// per row, fall back to dense, then reuse the larger buffers.
			for step, width := range []int{1, 3, k, 2, 1} {
				for i, r := range resp {
					clear(r)
					for j := range width {
						r[(labels[i]+j)%k] = 1 / float64(width)
					}
				}
				if width == 2 {
					resp[n-1][k-1] = math.SmallestNonzeroFloat64
				}
				saved := slices.Clone(resp)
				var g *gmmGroups
				if step == 0 {
					g = groups.initial(x, gmmRows(n, k), labels)
				} else {
					g = groups.active(x, resp)
				}
				if (g == nil) != (width == k) {
					t.Fatalf("width=%d group selection", width)
				}
				if g != nil {
					total := n * width
					if width == 2 {
						total++
					}
					if g.offsets[k] != total {
						t.Fatalf("active count %d want %d", g.offsets[k], total)
					}
				}
				if err := m.mStepGroups(x, resp, centered, make([]error, k), g); err != nil {
					t.Fatal(err)
				}
				for i := range resp {
					if &resp[i][0] != &saved[i][0] {
						t.Fatal("reordered responsibilities")
					}
				}
				if err := want.mStep(x, resp, centered, make([]error, k)); err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(m, want) {
					t.Fatalf("grouped moments differ d=%d cov=%v width=%d", d, cov, width)
				}
			}
		}
	}
}

func TestGMMGroupGuards(t *testing.T) {
	x := gmmRows(512, 32)
	for _, v := range []float64{math.Inf(1), math.NaN(), math.MaxFloat64} {
		x[511][31] = v
		if newGMMGroups(x, 8) != nil {
			t.Fatal("extreme input grouped")
		}
	}
	x[511][31] = 0
	g := newGMMGroups(x, 8)
	resp := gmmRows(len(x), 8)
	for _, v := range []float64{math.Inf(1), math.NaN(), -1, 2} {
		resp[511][7] = v
		if g.active(x, resp) != nil {
			t.Fatal("invalid weight grouped")
		}
	}
}
