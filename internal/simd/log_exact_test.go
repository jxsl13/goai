package simd

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestLogExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(57, 233))
	var x []float64
	// Neighbors of each power of two and the mantissa reduction boundary.
	for k := -1022; k <= 1023; k++ {
		for _, v := range []float64{1, math.Sqrt2} {
			b := math.Float64bits(math.Ldexp(v, k))
			for _, u := range []uint64{b - 1, b, b + 1} {
				if u >= 1<<52 {
					x = append(x, math.Float64frombits(u))
				}
			}
		}
	}
	y := []float32{math.SmallestNonzeroFloat32, math.MaxFloat32, 1}
	for range 1 << 17 {
		x = append(x, math.Float64frombits(uint64(1+rng.IntN(2046))<<52|rng.Uint64()>>12))
		y = append(y, math.Float32frombits(uint32(1+rng.IntN(254))<<23|rng.Uint32()>>9))
	}
	checkLogExact(t, x)
	checkLogExact(t, y)
	for _, n := range []int{0, 1, 2, 15, 16, 17, 31, 32, 33, 513, 1024} {
		checkLogExact(t, x[:n])
		checkLogExact(t, y[:n])
	}
	for _, v := range []float64{0, math.Copysign(0, -1), -2, math.NaN(), math.Inf(1), math.Inf(-1), math.SmallestNonzeroFloat64, math.Float64frombits(0x7ff0000000000012)} {
		for _, i := range []int{0, 1, 30, 31, 32} {
			a, b := slices.Clone(x[:33]), slices.Clone(y[:33])
			a[i], b[i] = v, float32(v)
			checkLogExact(t, a)
			checkLogExact(t, b)
		}
	}
}

func checkLogExact[T float32 | float64](t *testing.T, x []T) {
	t.Helper()
	for _, inPlace := range []bool{false, true} {
		buf := make([]T, len(x)+2)
		buf[0], buf[len(buf)-1] = 17, 23
		out := buf[1 : len(buf)-1]
		if inPlace {
			copy(out, x)
			LogExact(out, out)
		} else {
			LogExact(out, x)
		}
		if buf[0] != 17 || buf[len(buf)-1] != 23 {
			t.Fatal("overwrote neighboring element")
		}
		for i, v := range x {
			want := T(math.Log(float64(v)))
			if math.Float64bits(float64(want)) != math.Float64bits(float64(out[i])) {
				t.Fatalf("inPlace=%v element %d input %x got %x want %x", inPlace, i, v, out[i], want)
			}
		}
	}
}
