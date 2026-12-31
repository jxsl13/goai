package rl_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/rl"
)

func ExampleDiscountedReturnsBatchInto() {
	dst := make([]float64, 4)
	rl.DiscountedReturnsBatchInto(dst, []float64{1, 2, 4, 8}, 2, .5)
	fmt.Println(dst)
	// Output: [3 6 4 8]
}

func ExampleGAEBatchInto() {
	a, b := make([]float64, 4), make([]float64, 4)
	rl.GAEBatchInto(a, b, []float64{1, 2, 4, 8}, make([]float64, 4), []bool{true, false, false, false}, []float64{2, 2}, []bool{false, true}, .5, 1)
	fmt.Println(a, b)
	// Output: [1 6 5 8] [1 6 5 8]
}

func TestBatchReturns(t *testing.T) {
	for _, envs := range []int{1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 128} {
		for _, steps := range []int{0, 1, 2, 17, 513} {
			c := rolloutCase{"", steps, envs, 7}
			r, v, d, nv, nd := c.data()
			n := len(r)
			a, b, g := make([]float64, n), make([]float64, n), make([]float64, n)
			for _, params := range [][2]float64{{.99, .95}, {1, 1}, {.8, 0}, {0, .8}} {
				gamma, lambda := params[0], params[1]
				rl.DiscountedReturnsBatchInto(g, r, envs, gamma)
				rl.GAEBatchInto(a, b, r, v, d, nv, nd, gamma, lambda)
				for j := range envs {
					var acc, adv float64
					for i := n - envs + j; i >= 0; i -= envs {
						next, done := nv[j], nd[j]
						if i+envs < n {
							next, done = v[i+envs], d[i]
						}
						active := 1.
						if done {
							active = 0
						}
						delta := r[i] + gamma*next*active - v[i]
						adv = delta + gamma*lambda*active*adv
						acc = r[i] + gamma*acc
						if a[i] != adv || b[i] != adv+v[i] || g[i] != acc {
							t.Fatalf("steps=%d envs=%d index=%d got %g %g %g want %g %g %g", steps, envs, i, a[i], b[i], g[i], adv, adv+v[i], acc)
						}
					}
				}
			}
		}
	}
}

func TestBatchGAENonfinite(t *testing.T) {
	r, v, d, nv, nd := rolloutCase{"", 5, 9, 1}.data()
	v[20] = math.Inf(1)
	nv[0] = math.NaN()
	a, b := make([]float64, len(r)), make([]float64, len(r))
	rl.GAEBatchInto(a, b, r, v, d, nv, nd, .99, .95)
	for _, i := range []int{0, 2, 11} {
		if !math.IsNaN(a[i]) || !math.IsNaN(b[i]) {
			t.Fatalf("expected NaN at %d", i)
		}
	}
}

func TestBatchReturnShapes(t *testing.T) {
	x, d := make([]float64, 3), make([]bool, 3)
	for i, f := range []func(){
		func() { rl.DiscountedReturnsBatchInto(x, x, 0, .9) },
		func() { rl.DiscountedReturnsBatchInto(x, x, 2, .9) },
		func() { rl.DiscountedReturnsBatchInto(nil, x, 1, .9) },
		func() { rl.GAEBatchInto(x, x, x, x, d, nil, nil, .9, .9) },
		func() { rl.GAEBatchInto(x, x, x, x, d, x[:2], d[:2], .9, .9) },
		func() { rl.GAEBatchInto(x, x, x, x, d, x, d[:1], .9, .9) },
		func() { rl.GAEBatchInto(x, x, x, x, nil, x, d, .9, .9) },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("shape %d accepted", i)
				}
			}()
			f()
		}()
	}
}

func BenchmarkRolloutBatch(b *testing.B) {
	for _, c := range rolloutCases {
		r, v, d, nv, nd := c.data()
		a, tgt := make([]float64, len(r)), make([]float64, len(r))
		b.Run(c.name+"/discount", func(b *testing.B) {
			for b.Loop() {
				rl.DiscountedReturnsBatchInto(a, r, c.envs, .99)
			}
		})
		b.Run(c.name+"/gae", func(b *testing.B) {
			for b.Loop() {
				rl.GAEBatchInto(a, tgt, r, v, d, nv, nd, .99, .95)
			}
		})
	}
}

func TestExportRollout(t *testing.T) {
	dir := os.Getenv("GOAI_ROLLOUT_DIR")
	if dir == "" {
		t.Skip("set GOAI_ROLLOUT_DIR for external comparison")
	}
	for _, c := range rolloutCases {
		r, v, d, nv, nd := c.data()
		a, b, g := make([]float64, len(r)), make([]float64, len(r)), make([]float64, len(r))
		rl.DiscountedReturnsBatchInto(g, r, c.envs, .99)
		rl.GAEBatchInto(a, b, r, v, d, nv, nd, .99, .95)
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range []any{r, v, d, nv, nd, g, a, b} {
			if err := binary.Write(f, binary.LittleEndian, x); err != nil {
				f.Close()
				t.Fatal(err)
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestBatchMatchesSingle(t *testing.T) {
	for _, c := range rolloutCases {
		r, v, d, nv, nd := c.data()
		a, b, g := make([]float64, len(r)), make([]float64, len(r)), make([]float64, len(r))
		rl.DiscountedReturnsBatchInto(g, r, c.envs, .99)
		rl.GAEBatchInto(a, b, r, v, d, nv, nd, .99, .95)
		x, y, z := make([]float64, c.steps), make([]float64, c.steps), make([]bool, c.steps)
		for j := range c.envs {
			for i := range x {
				k := i*c.envs + j
				x[i], y[i], z[i] = r[k], v[k], d[k]
			}
			wantG := rl.DiscountedReturns(x, .99)
			wantA, wantB := rl.GAE(x, y, z, nv[j], nd[j], .99, .95)
			for i := range x {
				k := i*c.envs + j
				if math.Float64bits(a[k]) != math.Float64bits(wantA[i]) || math.Float64bits(b[k]) != math.Float64bits(wantB[i]) || math.Float64bits(g[k]) != math.Float64bits(wantG[i]) {
					t.Fatalf("%s environment %d step %d", c.name, j, i)
				}
			}
		}
	}
}
