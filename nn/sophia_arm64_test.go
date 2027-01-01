package nn

import (
	"math"
	"testing"
)

func TestSophiaNEON(t *testing.T) {
	testSophiaPrefix[float32](t)
	testSophiaPrefix[float64](t)
}

func testSophiaPrefix[T float32 | float64](t *testing.T) {
	const n = 83
	s := &Sophia{Beta1: .96, Beta2: .99, Gamma: .05, Eps: 1e-12, LR: .003, WeightDecay: .07}
	decay := 1 - s.LR*s.WeightDecay
	for _, bad := range []int{-1, 0, 9, 47, 79} {
		p, g := make([]T, n+2), make([]T, n+2)
		m, h := make([]float64, n+2), make([]float64, n+2)
		for i := range p {
			p[i] = T(math.Sin(float64(i)))
			g[i] = T(math.Cos(float64(i)))
			m[i] = float64(i-42) / 137
			h[i] = float64(i-3) / 5
		}
		if bad >= 0 {
			g[bad+1] = T(math.NaN())
		}
		oldP := append([]T(nil), p...)
		oldM := append([]float64(nil), m...)
		oldH := append([]float64(nil), h...)
		done := sophiaPrefix(p[1:n+1], g[1:n+1], m[1:n+1], h[1:n+1], s, decay)
		refreshed := sophiaEMAPrefix(h[1:n+1], g[1:n+1], s.Beta2)
		want := n &^ 7
		if bad >= 0 {
			want = bad &^ 7
		}
		if done != want || refreshed != want {
			t.Fatalf("bad=%d processed %d/%d want %d", bad, done, refreshed, want)
		}
		for i := range p {
			if i >= 1 && i <= want {
				gv := float64(g[i])
				oldM[i] = float64(s.Beta1*oldM[i]) + (1-s.Beta1)*gv
				ratio := oldM[i] / math.Max(s.Gamma*oldH[i], s.Eps)
				oldP[i] = T(float64(oldP[i])*decay - s.LR*clampf(ratio, 1))
				oldH[i] = s.Beta2*oldH[i] + float64((1-s.Beta2)*gv)
			}
			if p[i] != oldP[i] || m[i] != oldM[i] || h[i] != oldH[i] {
				t.Fatalf("bad=%d index %d got %g %g %g want %g %g %g", bad, i, p[i], m[i], h[i], oldP[i], oldM[i], oldH[i])
			}
		}
	}
}
