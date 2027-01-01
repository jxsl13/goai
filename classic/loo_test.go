package classic

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"
)

func without[T any](v []T, i int) []T { return slices.Delete(slices.Clone(v), i, i+1) }

// Every prediction must match a model that was really fitted without the row.
func TestLinearRegressionLeaveOneOutMatchesRefits(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, size := range [][2]int{{4, 1}, {7, 5}, {40, 3}, {90, 20}, {300, 65}} {
		n, d := size[0], size[1]
		x, y := make([][]float64, n), make([]float64, n)
		for i := range x {
			x[i] = make([]float64, d)
			for j := range x[i] {
				x[i][j] = 5 + rng.NormFloat64()
			}
			y[i] = 100 + 3*x[i][0] + rng.NormFloat64()
		}
		x[1][0] += 30 // one row with a high leverage
		model := LinearRegression{Coef: []float64{7}, Intercept: 8}
		got, err := model.LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		if model.Coef[0] != 7 || model.Intercept != 8 {
			t.Fatal("LeaveOneOut changed the model")
		}
		for i := range x {
			var fold LinearRegression
			if err := fold.Fit(without(x, i), without(y, i)); err != nil {
				t.Fatal(err)
			}
			want, _ := fold.Predict(x[i : i+1])
			if math.Abs(got[i]-want[0]) > 1e-7*math.Abs(want[0]) {
				t.Fatalf("%dx%d row %d: %v, refit %v", n, d, i, got[i], want[0])
			}
		}
	}
}

// Powers of a shifted variable lose every digit in the normal equations. The exact
// polynomial must still be recovered without the row.
func TestLinearRegressionLeaveOneOutIllConditioned(t *testing.T) {
	x, y := make([][]float64, 60), make([]float64, 60)
	for i := range x {
		v := 10 + float64(i)/59
		x[i] = []float64{v, v * v, v * v * v}
		y[i] = 1 - 2*v + 3*v*v - v*v*v
	}
	got, err := (&LinearRegression{}).LeaveOneOut(x, y)
	if err != nil {
		t.Fatal(err)
	}
	for i := range y {
		if math.Abs(got[i]-y[i]) > 1e-8*math.Abs(y[i]) {
			t.Fatalf("row %d: %v, want %v", i, got[i], y[i])
		}
	}
}

func TestLeaveOneOutErrors(t *testing.T) {
	line := [][]float64{{1}, {2}, {3}, {4}}
	// Rounding leaves a tiny remainder of the last column, not an exact zero.
	dependent, target := make([][]float64, 50), make([]float64, 50)
	rng := rand.New(rand.NewPCG(5, 6))
	for i := range dependent {
		a, b := rng.NormFloat64(), rng.NormFloat64()
		dependent[i], target[i] = []float64{a, b, 0.3*a - 0.7*b}, a
	}
	for name, c := range map[string]struct {
		x [][]float64
		y []float64
	}{
		"empty":               {nil, nil},
		"lengths":             {line, []float64{1}},
		"ragged":              {[][]float64{{1}, {2, 3}, {4}}, []float64{1, 2, 3}},
		"too few rows":        {line[:2], []float64{1, 2}},
		"collinear":           {[][]float64{{1, 2}, {2, 4}, {3, 6}, {5, 10}}, []float64{1, 2, 3, 4}},
		"linear combination":  {dependent, target},
		"constant":            {[][]float64{{0.1}, {0.1}, {0.1}, {0.1}}, []float64{1, 2, 3, 4}},
		"collinear without 2": {[][]float64{{1}, {1}, {9}, {1}}, []float64{1, 2, 3, 4}},
		"not finite":          {[][]float64{{1}, {math.NaN()}, {9}, {1}}, []float64{1, 2, 3, 4}},
	} {
		if got, err := (&LinearRegression{}).LeaveOneOut(c.x, c.y); err == nil {
			t.Errorf("regression, %s: got %v, want an error", name, got)
		}
	}
	for name, x := range map[string][][]float64{
		"empty": nil, "one row": line[:1], "constant without 2": {{1}, {1}, {9}, {1}},
	} {
		if got, err := NewGaussianNB().LeaveOneOut(x, make([]int, len(x))); err == nil {
			t.Errorf("naive Bayes, %s: got %v, want an error", name, got)
		}
	}
}

func TestGaussianNBLeaveOneOutMatchesRefits(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for trial := range 60 {
		n, d, classes := 3+rng.IntN(80), 1+rng.IntN(30), 1+rng.IntN(5)
		x, y := make([][]float64, n), make([]int, n)
		for i := range x {
			x[i], y[i] = make([]float64, d), 10*rng.IntN(classes)
			for j := range x[i] {
				x[i][j] = rng.NormFloat64() + 0.05*float64(y[i])
				switch trial % 4 {
				case 1: // one row can hold all the spread of a binary feature
					x[i][j] = float64(rng.IntN(8) / 7)
				case 2:
					x[i][j] *= math.Pow(10, float64(j%13*10-60))
				}
			}
		}
		if trial%4 == 3 {
			x[0][0] = 1e9 // an outlier hides the spread of the other rows
		}
		x[0][d-1]++
		x[1][d-1]--
		y[0] = 99 // a class that disappears without its only row
		model := NewGaussianNB(WithNBVarSmoothing(1e-7))
		got, err := model.LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		sums := newNBSums(x, y, d, 1e-7)
		scores, spread := make([]float64, len(sums.classes)), make([]float64, d)
		for i := range x {
			fold := NewGaussianNB(WithNBVarSmoothing(1e-7))
			if err := fold.Fit(without(x, i), without(y, i)); err != nil {
				t.Fatal(err)
			}
			label, _ := fold.Predict(x[i : i+1])
			joint, _ := fold.JointLogLikelihood(x[i : i+1])
			if !sums.scoreWithout(i, scores, spread) {
				t.Fatal("no variance")
			}
			// Scores omit terms shared by all classes, so compare differences.
			first := slices.Index(sums.classes, fold.Classes()[0])
			best, second := math.Inf(-1), math.Inf(-1)
			for k, c := range fold.Classes() {
				v := joint[0][k]
				if v > best {
					best, second = v, best
				} else {
					second = max(second, v)
				}
				a := scores[slices.Index(sums.classes, c)] - scores[first]
				b := v - joint[0][0]
				if tol := 1e-8 * (1 + math.Abs(v) + math.Abs(joint[0][0])); math.Abs(a-b) > tol {
					t.Fatalf("trial %d row %d class %d: margin %v, refit %v", trial, i, c, a, b)
				}
			}
			if got[i] != label[0] && best-second > 1e-7*(1+math.Abs(best)) {
				t.Fatalf("trial %d row %d: label %d, refit %d", trial, i, got[i], label[0])
			}
		}
	}
}

func ExampleLinearRegression_LeaveOneOut() {
	x := [][]float64{{1}, {2}, {3}, {4}, {5}}
	y := []float64{1, 2, 3, 4, 10}
	predicted, _ := (&LinearRegression{}).LeaveOneOut(x, y)
	fmt.Printf("%.1f\n", predicted[4]) // the line through the other four points
	// Output: 5.0
}

func ExampleGaussianNB_LeaveOneOut() {
	x := [][]float64{{1}, {1.2}, {0.9}, {5}, {5.1}, {4.8}}
	y := []int{0, 0, 0, 1, 1, 0} // the last label is wrong
	labels, _ := NewGaussianNB().LeaveOneOut(x, y)
	fmt.Println(labels[:3], labels[5])
	// Output: [0 0 0] 1
}

// TestLeaveOneOutCompare checks and times the cases that
// internal/benchcompare/loo_compare.py writes to GOAI_LOO_DATA.
func TestLeaveOneOutCompare(t *testing.T) {
	path := os.Getenv("GOAI_LOO_DATA")
	if path == "" {
		t.Skip("set GOAI_LOO_DATA")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		X          [][]float64
		Y, Linear  []float64
		Labels, NB []int
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		n, d := len(c.X), len(c.X[0])
		predicted, err := (&LinearRegression{}).LeaveOneOut(c.X, c.Y)
		if err != nil {
			t.Fatal(err)
		}
		worst := 0.0
		for i, want := range c.Linear {
			worst = max(worst, math.Abs(predicted[i]-want))
		}
		labels, err := NewGaussianNB().LeaveOneOut(c.X, c.Labels)
		if err != nil {
			t.Fatal(err)
		}
		if worst > 1e-9 || !slices.Equal(labels, c.NB) {
			t.Errorf("%dx%d: regression differs by %g, equal labels: %v", n, d, worst, slices.Equal(labels, c.NB))
		}
		for name, run := range map[string]func(){
			"linear": func() { _, _ = (&LinearRegression{}).LeaveOneOut(c.X, c.Y) },
			"nb":     func() { _, _ = NewGaussianNB().LeaveOneOut(c.X, c.Labels) },
		} {
			var times []float64
			for end := time.Now().Add(300 * time.Millisecond); time.Now().Before(end) || len(times) < 5; {
				start := time.Now()
				run()
				times = append(times, float64(time.Since(start).Nanoseconds())/1e6)
			}
			slices.Sort(times)
			fmt.Printf("goai %s %dx%d %.5f ms\n", name, n, d, times[len(times)/2])
		}
	}
}
