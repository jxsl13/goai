package classic

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

func ExampleKNNClassifier_LeaveOneOut() {
	x := [][]float64{{0}, {0}, {5}, {6}}
	labels, err := NewKNNClassifier(WithKNNK(1)).LeaveOneOut(x, []int{1, 2, 3, 3})
	fmt.Println(labels, err)
	// Output: [2 1 3 3] <nil>
}

func ExampleKNNRegressor_LeaveOneOut() {
	x := [][]float64{{0}, {1}, {4}}
	pred, err := NewKNNRegressor(WithKNNK(1)).LeaveOneOut(x, []float64{2, 3, 9})
	fmt.Println(pred, err)
	// Output: [3 2 3] <nil>
}

func TestKNNLeaveOneOutRefits(t *testing.T) {
	for _, size := range [][2]int{{2, 1}, {13, 2}, {35, 7}, {131, 1}, {133, 4}, {149, 33}, {165, 64}} {
		n, d := size[0], size[1]
		x, y := knnGeometryData(n, d, "uniform")
		targets := make([]float64, n)
		for i, r := range x {
			if d == 64 {
				for j, v := range r {
					r[j] = math.Round(v)
				}
			}
			if i%4 == 0 {
				x[i] = x[0]
			}
			if d == 4 {
				y[i] = 300 - i
			}
			targets[i] = math.Sin(float64(i))
		}
		for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
			for _, weight := range []KNNWeights{KNNUniform, KNNDistance} {
				for _, k := range []int{1, min(5, n-1), n - 1} {
					opts := []KNNOption{WithKNNK(k), WithKNNMetric(metric), WithKNNWeights(weight)}
					cls, reg := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
					got, err := cls.LeaveOneOut(x, y)
					if err != nil {
						t.Fatal(err)
					}
					pred, err := reg.LeaveOneOut(x, targets)
					if err != nil {
						t.Fatal(err)
					}
					for i := range x {
						train := without(x, i)
						if err := cls.Fit(train, without(y, i)); err != nil {
							t.Fatal(err)
						}
						if err := reg.Fit(train, without(targets, i)); err != nil {
							t.Fatal(err)
						}
						a, err := cls.Predict(x[i : i+1])
						if err != nil {
							t.Fatal(err)
						}
						b, err := reg.Predict(x[i : i+1])
						if err != nil {
							t.Fatal(err)
						}
						same := pred[i] == b[0]
						if weight == KNNUniform && k == n-1 {
							same = math.Abs(pred[i]-b[0]) < 1e-14
						}
						if got[i] != a[0] || !same {
							t.Fatalf("shape=%v metric=%d weight=%d k=%d row=%d got %d,%g want %d,%g", size, metric, weight, k, i, got[i], pred[i], a[0], b[0])
						}
					}
				}
			}
		}
	}
}

func TestKNNLeaveOneOutIdentity(t *testing.T) {
	x, y := knnGeometryData(257, 32, "uniform")
	for i := range x {
		x[i] = x[0]
	}
	y[0], y[1] = 100, -1
	m := NewKNNClassifier(WithKNNK(1), WithKNNWeights(KNNDistance))
	if err := m.Fit([][]float64{{0}, {1}}, []int{3, 4}); err != nil {
		t.Fatal(err)
	}
	labels, err := m.LeaveOneOut(x, y)
	if err != nil || labels[0] != -1 || labels[256] != 100 {
		t.Fatalf("duplicate exclusion: %v %v", labels, err)
	}
	if out, err := m.Predict([][]float64{{0}}); err != nil || !slices.Equal(out, []int{3}) {
		t.Fatal("modified fitted model")
	}
	labels, err = m.LeaveOneOut([][]float64{{0}, {1e300}, {-1e300}}, []int{-1, 6, 7})
	if err != nil || !slices.Equal(labels, []int{6, -1, -1}) {
		t.Fatalf("overflow tie: %v %v", labels, err)
	}
}

func TestKNNLeaveOneOutInvalid(t *testing.T) {
	for _, x := range [][][]float64{nil, {{1}}, {{1}, {1, 2}}, {{0}, {math.NaN()}}, {{math.Inf(1)}, {3}}} {
		if _, err := NewKNNClassifier(WithKNNK(1)).LeaveOneOut(x, make([]int, len(x))); err == nil {
			t.Fatal("invalid input accepted")
		}
		if _, err := NewKNNRegressor(WithKNNK(1)).LeaveOneOut(x, make([]float64, len(x))); err == nil {
			t.Fatal("invalid input accepted")
		}
	}
	if _, err := NewKNNClassifier(WithKNNK(2)).LeaveOneOut([][]float64{{1}, {2}}, []int{1, 2}); err == nil {
		t.Fatal("k exceeds fold size")
	}
}

func TestKNNLeaveOneOutRepeated(t *testing.T) {
	for _, mode := range []string{"complete", "partial", "collision", "underflow"} {
		x, y := knnGeometryData(321, 4, "uniform")
		targets := make([]float64, len(x))
		for i, r := range x {
			copy(r, x[i%13])
			targets[i] = float64(i%19) - 8
			switch mode {
			case "partial":
				if i == 320 {
					r[1] += 1
				}
			case "collision":
				r[0], r[2], r[3] = 0, 0, 0
			case "underflow":
				r[0], r[1], r[2], r[3] = float64(i%13)*1e-200, 0, 0, 0
			}
		}
		// Adjacent copies qualify for grouping even when the sampled
		// coordinates collide for every row.
		for i := 1; i < 16; i++ {
			copy(x[i], x[0])
		}
		if !repeatedQueries(x) {
			t.Fatalf("%s missed duplicates", mode)
		}
		for _, weight := range []KNNWeights{KNNUniform, KNNDistance} {
			cfg := knnConfig{k: 7, weights: weight}
			cls, reg := NewKNNClassifier(WithKNNK(7), WithKNNWeights(weight)), NewKNNRegressor(WithKNNK(7), WithKNNWeights(weight))
			a, err := cls.LeaveOneOut(x, y)
			if err != nil {
				t.Fatal(err)
			}
			b, err := reg.LeaveOneOut(x, targets)
			if err != nil {
				t.Fatal(err)
			}
			for i := range x {
				train := without(x, i)
				nb := nearest(train, x[i], cfg)
				classes, yi := encodeLabels(without(y, i))
				ref := KNNClassifier{cfg: cfg, classes: classes, yi: yi}
				avg := KNNRegressor{cfg: cfg, y: without(targets, i)}
				if a[i] != ref.vote(nb, new(knnScratch)) || b[i] != avg.average(nb, new(knnScratch)) {
					t.Fatalf("%s row %d weight %d", mode, i, weight)
				}
			}
		}
	}
}

func TestKNNAllOtherMeans(t *testing.T) {
	got := allOtherMeans([]float64{1e100, 1, 2, -1e100})
	if got[1] != 2.0/3 || got[2] != 1.0/3 {
		t.Fatalf("cancellation: %v", got)
	}
	if allOtherMeans([]float64{math.MaxFloat64, math.MaxFloat64, 1}) != nil {
		t.Fatal("overflow should fall back")
	}
}

func TestKNNLeaveOneOutSplitGroups(t *testing.T) {
	x := gmmRows(300, 4)
	y := make([]int, len(x))
	for i, r := range x {
		if i >= 100 && i < 200 {
			r[1] = 1
		}
		y[i] = i / 100
	}
	got, err := NewKNNClassifier().LeaveOneOut(x, y)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != int(x[i][1]) {
			t.Fatalf("row %d got %d", i, v)
		}
	}
}
