package sampling

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestArgmax(t *testing.T) {
	t.Run("float32", testArgmax[float32])
	t.Run("float64", testArgmax[float64])
}

func testArgmax[T float32 | float64](t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	for _, n := range []int{0, 1, 3, 127, 128, 129, 255, 256, 257, 513, 8195} {
		row := make([]T, n)
		check := func() {
			t.Helper()
			want := 0
			for i := range row {
				if row[i] > row[want] {
					want = i
				}
			}
			if got := Argmax(row); got != want {
				t.Fatalf("length %d: index %d, want %d", n, got, want)
			}
		}
		check()
		for i := range row {
			row[i] = T(rng.IntN(32) - 16)
		}
		check()
		for _, i := range []int{n - 1, 129, 128, 127, 4, 1, 0} {
			if i >= 0 && i < n {
				row[i] = T(math.Inf(1))
				check()
				row[i] = T(math.NaN())
				check()
			}
		}
		// Put equal maxima in different lanes and blocks, including the tail.
		for i := range row {
			row[i] = T(math.Inf(-1))
		}
		check()
		for _, i := range []int{n - 1, 256, 129, 127, 3, 0} {
			if i >= 0 && i < n {
				row[i] = T(math.Copysign(0, -1))
				check()
			}
		}
	}
}
