package classic

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// requestData draws noisy classes so trees stay deep and held-out rows take
// paths that branch history cannot predict.
func requestData(n, d, classes int) (x [][]float64, labels []int, y []float64) {
	return separatedData(n, d, classes, 1.5)
}

// separatedData shifts one feature per class. A large gap yields small trees
// whose votes agree.
func separatedData(n, d, classes int, gap float64) (x [][]float64, labels []int, y []float64) {
	rng := rand.New(rand.NewPCG(20261231, uint64(classes)))
	x, labels, y = make([][]float64, n), make([]int, n), make([]float64, n)
	for i := range x {
		x[i], labels[i] = make([]float64, d), i%classes
		for j := range x[i] {
			x[i][j] = rng.NormFloat64()
		}
		x[i][labels[i]%d] += gap
		y[i] = 2*x[i][0] + x[i][1]*x[i][2] + 0.1*rng.NormFloat64()
	}
	return x, labels, y
}

// BenchmarkForestRequests reports time per call for consecutive held-out rows.
func BenchmarkForestRequests(b *testing.B) {
	for _, tc := range []struct {
		rows, trees, depth, classes int
		gap                         float64
	}{
		{4096, 100, -1, 2, 1.5}, {4096, 100, 4, 2, 1.5}, {4096, 100, -1, 40, 1.5}, {4096, 10, -1, 2, 1.5}, {40000, 100, -1, 2, 1.5},
		{4096, 100, 1, 2, 1.5}, {4096, 100, 2, 2, 1.5}, {4096, 100, -1, 2, 4}, {4096, 100, -1, 2, 6}, {4096, 100, -1, 2, 12},
	} {
		const held = 4096
		x, labels, y := separatedData(tc.rows+held, 20, tc.classes, tc.gap)
		cls := NewRandomForestClassifier(WithNumTrees(tc.trees), WithForestMaxDepth(tc.depth), WithSeed(5))
		reg := NewRandomForestRegressor(WithNumTrees(tc.trees), WithForestMaxDepth(tc.depth), WithSeed(5))
		if err := cls.Fit(x[:tc.rows], labels[:tc.rows]); err != nil {
			b.Fatal(err)
		}
		if err := reg.Fit(x[:tc.rows], y[:tc.rows]); err != nil {
			b.Fatal(err)
		}
		q := x[tc.rows:]
		for _, batch := range []int{1, 4, 16, 64, 512, held} {
			name := fmt.Sprintf("n%d-t%d-depth%d-c%d-gap%g/batch%d", tc.rows, tc.trees, tc.depth, tc.classes, tc.gap, batch)
			run := func(kind string, predict func([][]float64) error) {
				b.Run(kind+"/"+name, func(b *testing.B) {
					b.ReportAllocs()
					at := 0
					for b.Loop() {
						if err := predict(q[at : at+batch]); err != nil {
							b.Fatal(err)
						}
						at = (at + batch) % held
					}
				})
			}
			run("cls", func(q [][]float64) error { _, err := cls.Predict(q); return err })
			run("reg", func(q [][]float64) error { _, err := reg.Predict(q); return err })
		}
	}
}

func BenchmarkTreeRequests(b *testing.B) {
	const held = 4096
	x, labels, y := requestData(2*held, 20, 2)
	cls, reg := NewDecisionTreeClassifier(), NewDecisionTreeRegressor()
	if err := cls.Fit(x[:held], labels[:held]); err != nil {
		b.Fatal(err)
	}
	if err := reg.Fit(x[:held], y[:held]); err != nil {
		b.Fatal(err)
	}
	q := x[held:]
	for _, batch := range []int{1, 3, 4, 16, 63, 512, held} {
		b.Run(fmt.Sprintf("cls/batch%d", batch), func(b *testing.B) {
			at := 0
			for b.Loop() {
				if _, err := cls.Predict(q[at : at+batch]); err != nil {
					b.Fatal(err)
				}
				at = (at + batch) % (held - batch + 1)
			}
		})
		b.Run(fmt.Sprintf("reg/batch%d", batch), func(b *testing.B) {
			at := 0
			for b.Loop() {
				if _, err := reg.Predict(q[at : at+batch]); err != nil {
					b.Fatal(err)
				}
				at = (at + batch) % (held - batch + 1)
			}
		})
	}
}
