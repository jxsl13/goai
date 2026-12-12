package fmath

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestArgmax(t *testing.T) {
	t.Run("float32", checkArgmax[float32])
	t.Run("float64", checkArgmax[float64])
}

func checkArgmax[T float32 | float64](t *testing.T) {
	for _, size := range []int{0, 1, 127, 128, 129, 256, 511} {
		row := make([]T, size)
		for i := range row {
			row[i] = T(math.NaN())
		}
		check := func(want int) {
			t.Helper()
			if got := Argmax(row); got != want {
				t.Fatalf("length %d: index %d, want %d", size, got, want)
			}
		}
		check(0)
		if size > 1 {
			row[size-1] = T(math.Inf(-1))
			check(0)
			row[size-1] = -3
			check(size - 1)
		}
		if size > 128 {
			row[128] = T(math.Inf(1))
			check(128)
			row[127] = row[128]
			check(127)
		}
	}
}

func TestArgmaxLargeRows(t *testing.T) {
	verifyLargeArgmax[float32](t)
	verifyLargeArgmax[float64](t)
}

func verifyLargeArgmax[T float32 | float64](t *testing.T) {
	rng := rand.New(rand.NewPCG(1734, 1769))
	for _, n := range []int{128, 129, 255, 256, 257, 513, 32000, 32001} {
		row := make([]T, n)
		for rep := 0; rep < 12; rep++ {
			for i := range row {
				row[i] = T(rng.IntN(1<<15) - 1<<14)
			}
			if rep%4 == 0 {
				row[rng.IntN(n)] = T(math.NaN())
			}
			if rep%4 == 1 {
				row[rng.IntN(n)] = T(math.Inf(1))
			}
			if rep%4 == 2 {
				for i := range row {
					row[i] = T(math.Inf(-1))
				}
				row[n-1] = 1
			}
			if rep%4 == 3 {
				for i := range row {
					row[i] = T(math.Inf(-1))
				}
				row[n/3] = 0
				row[n-1] = T(math.Copysign(0, -1))
			}
			if got, want := Argmax(row), scalarArgmax(row); got != want {
				t.Fatalf("len=%d rep=%d got=%d want=%d", n, rep, got, want)
			}
		}
	}
}
