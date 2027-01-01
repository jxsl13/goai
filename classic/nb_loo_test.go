package classic

import (
	"math"
	"slices"
	"sync"
	"testing"
)

// Check every interval against the original score and every decision
// against the full fold, including both sides of vector boundaries.
func TestNBLeaveOneOutBounds(t *testing.T) {
	for _, d := range []int{4, 7, 8, 9, 16, 31, 64, 129, 257, 784, 4096} {
		x, y := looData(nbCase{"bounds", 145, d, 5, 0})
		for trial, smoothing := range []float64{0, 1e-9, 1e-7, 1e-5, .01} {
			if trial == 2 {
				x[0][0] = 1e8
			}
			if trial == 3 {
				x[0][0] = 1
				for _, r := range x {
					r[1] *= 1e-30
				}
			}
			s := newNBSums(x, y, d, smoothing)
			p := s.prepareBounds(d)
			checkFoldBounds(t, s)
			if p != nil {
				p.release()
			}
		}
	}
}

func checkFoldBounds(t *testing.T, s *nbSums) {
	t.Helper()
	n, d, k := len(s.x), len(s.x[0]), len(s.classes)
	scores, spread := make([]float64, k), make([]float64, d)
	for i, row := range s.x {
		full := s.without(k, i, nil)
		if fast := s.widestWithout(i); fast != full {
			t.Fatalf("row %d widest %g, want %g", i, fast, full)
		}
		got, ok := s.foldLabel(i, scores, spread)
		if ok != s.scoreWithout(i, scores, spread) {
			t.Fatalf("row %d changed fold validity", i)
		}
		if !ok {
			continue
		}
		eps := s.smoothing * (full / float64(n-1))
		best, high := 0, math.Inf(-1)
		for c, v := range scores {
			if v > high {
				best, high = c, v
			}
			if s.cached(i, c, eps) {
				est, margin := s.bounds[c].estimate(row, s.mean[c], eps)
				if !(math.Abs(est-v) <= margin) {
					t.Fatalf("d=%d row %d class %d exact %g, estimate %g ± %g", d, i, c, v, est, margin)
				}
			}
		}
		if got != best {
			t.Fatalf("d=%d row %d got %d want %d", d, i, got, best)
		}
	}
}

func TestNBLeaveOneOutTiedBounds(t *testing.T) {
	x, y := looData(nbCase{"ties", 600, 17, 3, 0})
	for i := 0; i < len(x); i += 3 {
		copy(x[i+1], x[i])
		copy(x[i+2], x[i])
	}
	for mode := range 4 {
		switch mode {
		case 1:
			x[1][0] = math.Nextafter(x[1][0], math.Inf(1))
		case 2:
			y[0] = 101
		case 3:
			for _, r := range x {
				r[0] += 1e10
			}
		}
		s := newNBSums(x, y, 17, 1e-9)
		p := s.prepareBounds(17)
		if mode == 0 && !s.cached(0, 1, 1e-9) {
			t.Fatal("missing cached tie")
		}
		checkFoldBounds(t, s)
		if p != nil {
			p.release()
		}
	}
}

func TestNBLeaveOneOutConcurrent(t *testing.T) {
	for _, d := range []int{32, 257} {
		x, y := looData(nbCase{"parallel", 321, d, 11, 0})
		model := NewGaussianNB()
		if err := model.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		want, err := model.LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		pred, err := model.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				got, err := model.LeaveOneOut(x, y)
				if err != nil || !slices.Equal(got, want) {
					t.Errorf("d=%d inconsistent fold labels: %v", d, err)
				}
				labels, err := model.Predict(x)
				if err != nil || !slices.Equal(labels, pred) {
					t.Errorf("d=%d changed predictions: %v", d, err)
				}
			})
		}
		wg.Wait()
	}
}
