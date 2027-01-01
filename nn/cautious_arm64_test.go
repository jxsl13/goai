package nn

import (
	"math"
	"slices"
	"testing"
)

func TestCautiousNEON(t *testing.T) {
	testCautiousPrefix[float32](t)
	testCautiousPrefix[float64](t)
}

func testCautiousPrefix[T float32 | float64](t *testing.T) {
	const n = 83
	for _, bad := range []int{-1, 0, 9, 47, 79} {
		p, g := make([]T, n+2), make([]T, n+2)
		m, v, u := make([]float64, n+2), make([]float64, n+2), make([]float64, n+2)
		for i := range p {
			p[i] = T(math.Sin(float64(i)))
			g[i] = T(math.Cos(float64(i)))
			m[i] = float64(i-42) / 137
			v[i] = float64(i) / 31
			u[i] = 42
		}
		g[2] = 0
		if bad >= 0 {
			g[bad+1] = T(math.NaN())
		}
		wp, wm, wv, wu := slices.Clone(p), slices.Clone(m), slices.Clone(v), slices.Clone(u)
		b1, b2, lr, eps, ic1, ic2 := .91, .997, .003, 1e-8, 3.7, 5.1
		done, kept := cautiousPrefix(g[1:n+1], m[1:n+1], v[1:n+1], u[1:n+1], b1, b2, lr, eps, ic1, ic2)
		want := n &^ 3
		if bad >= 0 {
			want = bad &^ 3
		}
		if done != want {
			t.Fatalf("bad=%d processed %d want %d", bad, done, want)
		}
		count := 0
		for i := 1; i <= done; i++ {
			gv := float64(g[i])
			wm[i] = b1*wm[i] + float64((1-b1)*gv)
			wv[i] = b2*wv[i] + float64((1-b2)*gv*gv)
			val := lr * (wm[i] * ic1) / (math.Sqrt(wv[i]*ic2) + eps)
			if val*gv <= 0 {
				val = 0
			} else {
				count++
			}
			wu[i] = val
		}
		if count != kept {
			t.Fatalf("got %d survivors want %d", kept, count)
		}
		for i := range m {
			if m[i] != wm[i] || v[i] != wv[i] || math.Float64bits(u[i]) != math.Float64bits(wu[i]) {
				t.Fatalf("bad=%d index %d moment or direction mismatch", bad, i)
			}
		}
		if bad >= 0 {
			u[bad+1] = math.NaN()
			want = bad &^ 7
		}
		decay, scale := .9997, 1.357
		done = cautiousApply(p[1:n+1], u[1:n+1], decay, scale)
		if done != want {
			t.Fatalf("bad=%d applied %d want %d", bad, done, want)
		}
		for i := 1; i <= done; i++ {
			wp[i] = T(float64(float64(wp[i])*decay) - u[i]*scale)
		}
		if !slices.Equal(p, wp) {
			t.Fatalf("bad=%d unexpected parameter write", bad)
		}
	}
}

// Positive operands whose product underflows must still be masked.
func TestCautiousNEONUnderflow(t *testing.T) {
	g, m, v, u := make([]float64, 64), make([]float64, 64), make([]float64, 64), make([]float64, 64)
	for i := range g {
		g[i] = 1e-200
	}
	done, kept := cautiousPrefix(g, m, v, u, 0, 0, 1, 1, 1, 1)
	if done != 64 || kept != 0 {
		t.Fatalf("done=%d kept=%d", done, kept)
	}
	for _, value := range u {
		if value != 0 {
			t.Fatal("retained underflowed product")
		}
	}
}
