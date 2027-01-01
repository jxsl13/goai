package nn

import (
	"math"
	"testing"
)

func TestAdEMAMixNEON(t *testing.T) {
	for _, native := range []bool{false, true} {
		checkAdEMAMixNEON[float32](t, native)
		checkAdEMAMixNEON[float64](t, native)
	}
}

// Spell out the scalar ARM64 contractions so a one-bit difference
// in either momentum cannot be hidden by final weight rounding.
func checkAdEMAMixNEON[T float32 | float64](t *testing.T, native bool) {
	a := NewAdEMAMix(nil, .003, WithAdEMAMixBetas(.87, .96, .997), WithAdEMAMixAlpha(4.2), WithAdEMAMixWeightDecay(.03))
	ic1, ic2 := 1/(1-a.Beta1), 1/(1-a.Beta2)
	for _, n := range []int{0, 63, 64, 65, 66, 67, 1027} {
		for _, nan := range []bool{false, true} {
			p, g := make([]T, n), make([]T, n)
			m1, m2, v := make([]float64, n), make([]float64, n), make([]float64, n)
			for i := range n {
				p[i] = T(math.Cos(float64(i)))
				g[i] = T(math.Sin(float64(i)) * .7)
				m1[i], m2[i], v[i] = float64(i)*.003, float64(i)*-.005, float64(i)*.0001
			}
			want := n &^ 3
			if n < 64 {
				want = 0
			} else if nan {
				g[35] = T(math.NaN())
				want = 32
			}
			done := adEMAMixPrefix(p, g, m1, m2, v, a, ic1, ic2, native)
			if done != want {
				t.Fatalf("%T native=%v n=%d NaN=%v processed %d want %d", p, native, n, nan, done, want)
			}
			for i := range n {
				x := T(math.Cos(float64(i)))
				f, s, r := float64(i)*.003, float64(i)*-.005, float64(i)*.0001
				if i < done {
					y := float64(g[i])
					ema := func(beta, prev float64) float64 {
						if native {
							return math.FMA(1-beta, y, beta*prev)
						}
						return math.FMA(beta, prev, (1-beta)*y)
					}
					f, s = ema(a.Beta1, f), ema(a.Beta3, s)
					r = math.FMA(a.Beta2, r, (1-a.Beta2)*y*y)
					u := math.FMA(a.Alpha, s, f*ic1) / (math.Sqrt(r*ic2) + a.Eps)
					x = T(math.FMA(-a.LR, math.FMA(a.WeightDecay, float64(x), u), float64(x)))
				}
				for j, pair := range [4][2]float64{{float64(p[i]), float64(x)}, {m1[i], f}, {m2[i], s}, {v[i], r}} {
					if math.Float64bits(pair[0]) != math.Float64bits(pair[1]) {
						t.Fatalf("%T native=%v n=%d index %d field %d got %x want %x", p, native, n, i, j, pair[0], pair[1])
					}
				}
			}
		}
	}
}
