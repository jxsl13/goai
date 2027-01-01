package nn

import (
	"math"
	"slices"
	"testing"
)

func TestMARSNEON(t *testing.T) {
	testMARSPrefix[float32](t)
	testMARSPrefix[float64](t)
}

// One element per call forces the ordinary scalar implementation.
// A rejected group must leave all four destinations untouched.
func testMARSPrefix[T float32 | float64](t *testing.T) {
	const n = 83
	for _, scale := range []float64{1, .0137} {
		for _, bad := range []int{-1, 0, 9, 47, 79} {
			p, g := make([]T, n+2), make([]T, n+2)
			m, v, prev := make([]float64, n+2), make([]float64, n+2), make([]float64, n+2)
			for i := range p {
				p[i] = T(math.Sin(float64(i)))
				g[i] = T(math.Cos(float64(i)))
				m[i] = float64(i-42) / 137
				v[i] = float64(i) / 31
				prev[i] = math.Sin(float64(i * 5))
			}
			if bad >= 0 {
				g[bad+1] = T(math.NaN())
			}
			r := &marsUpdate{b1: .95, b2: .99, lr: .007, eps: 1e-8, c1: .137, c2: .032, decay: .9993, factor: .475, scale: scale}
			wp, wm, wv, wprev := slices.Clone(p), slices.Clone(m), slices.Clone(v), slices.Clone(prev)
			done := marsPrefix(p[1:n+1], g[1:n+1], m[1:n+1], v[1:n+1], prev[1:n+1], r)
			want := n &^ 3
			if bad >= 0 {
				want = bad &^ 3
			}
			if done != want {
				t.Fatalf("bad=%d processed %d want %d", bad, done, want)
			}
			for i := 1; i <= done; i++ {
				marsTile(wp[i:i+1], g[i:i+1], wm[i:i+1], wv[i:i+1], wprev[i:i+1], r)
			}
			for i := range p {
				if math.Float64bits(float64(p[i])) != math.Float64bits(float64(wp[i])) || math.Float64bits(m[i]) != math.Float64bits(wm[i]) || math.Float64bits(v[i]) != math.Float64bits(wv[i]) || math.Float64bits(prev[i]) != math.Float64bits(wprev[i]) {
					t.Fatalf("scale=%g bad=%d index %d got %g %g %g %g want %g %g %g %g", scale, bad, i, p[i], m[i], v[i], prev[i], wp[i], wm[i], wv[i], wprev[i])
				}
			}
			r.factor = 0
			if marsPrefix(p, g, m, v, prev, r) != 0 {
				t.Fatal("zero correction must skip vector path")
			}
		}
	}
}
