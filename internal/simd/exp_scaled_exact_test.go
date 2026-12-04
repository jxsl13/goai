package simd

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestExpScaledF64Exact(t *testing.T) {
	rng := rand.New(rand.NewPCG(1239, 815))
	x := []float64{-745, -709, -700, -1, math.Copysign(0, -1), 0, 1, 700, 709, 710, math.Inf(1), math.Inf(-1), math.Float64frombits(0x7ff8000000000037), -.1, -.2, -.3, -.4}
	for k := -990; k <= 990; k++ {
		v := (float64(k) + .5) * math.Ln2
		x = append(x, math.Nextafter(v, math.Inf(-1)), v, math.Nextafter(v, math.Inf(1)))
	}
	for range 20000 {
		x = append(x, (rng.Float64()*2-1)*701)
	}
	for _, scale := range []float64{1, -.175, 3.125, 0} {
		for _, inPlace := range []bool{false, true} {
			buf := make([]float64, len(x)+2)
			buf[0], buf[len(buf)-1] = 7, 9
			dst := buf[1 : len(buf)-1]
			src := slices.Clone(x)
			if inPlace {
				copy(dst, src)
				src = dst
			}
			if !TryExpScaledF64Exact(dst, src, scale) {
				for i, v := range dst {
					want := 0.
					if inPlace {
						want = x[i]
					}
					if math.Float64bits(v) != math.Float64bits(want) {
						t.Fatal("fallback modified input or output")
					}
				}
				continue
			}
			for i, v := range x {
				want := math.Exp(scale * v)
				if math.Float64bits(dst[i]) != math.Float64bits(want) {
					t.Fatalf("exp(%g * %g): got %x want %x", scale, v, math.Float64bits(dst[i]), math.Float64bits(want))
				}
				if !inPlace && math.Float64bits(src[i]) != math.Float64bits(v) {
					t.Fatal("modified source")
				}
			}
			if buf[0] != 7 || buf[len(buf)-1] != 9 {
				t.Fatal("modified destination guard")
			}
		}
	}
}
