package classic

import (
	"math/rand"
	"runtime"
	"testing"
)

// Compare the serial and parallel paths for whole and partial batches.
// Both sizes exceed the class-feature work threshold.
func TestNBPredictClaimedRowsMatchSerial(t *testing.T) {
	rng := rand.New(rand.NewSource(19))
	for _, n := range []int{4000, 5003} {
		const d, k = 6, 3
		x := make([][]float64, n)
		y := make([]int, n)
		for i := range x {
			x[i] = make([]float64, d)
			for j := range x[i] {
				x[i][j] = rng.NormFloat64()
			}
			y[i] = rng.Intn(k)
		}
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		prev := runtime.GOMAXPROCS(1)
		serial, err := m.Predict(x)
		runtime.GOMAXPROCS(prev)
		if err != nil {
			t.Fatal(err)
		}
		par, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		if len(serial) != len(par) {
			t.Fatalf("n=%d: %d vs %d rows", n, len(serial), len(par))
		}
		for i := range serial {
			if serial[i] != par[i] {
				t.Fatalf("n=%d row %d: serial %v, claimed %v", n, i, serial[i], par[i])
			}
		}
	}
}
