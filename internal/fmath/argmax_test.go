package fmath

import (
	"math"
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
