package nn

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestGaLoreDenseProjectionBits(t *testing.T) {
	for _, shape := range []struct{ m, n, r int }{{7, 13, 5}, {13, 7, 5}, {129, 519, 9}, {519, 129, 9}, {128, 512, 16}, {512, 128, 16}, {256, 256, 32}} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			m, n, r := shape.m, shape.n, shape.r
			t.Run(fmt.Sprintf("%dx%d/r%d/%s", m, n, r, dt), func(t *testing.T) {
				rng := rand.New(rand.NewSource(42))
				proj := randRows(rng, r, min(m, n))
				left := m <= n
				view := func() *tensor.Tensor {
					x := tensor.New(dt, tensor.Shape{m + 2, n})
					for i := range m + 2 {
						for j := range n {
							x.SetF64(rng.NormFloat64(), i, j)
						}
					}
					y, err := x.Slice(0, 1, m+1)
					if err != nil {
						t.Fatal(err)
					}
					return y
				}
				g, p := view(), view()
				want := galoreProjectDownRef(matAt(g), proj, left)
				got := galoreReduce(g, nil, proj, left)
				assertFlatBitsEqual(t, got, want, "reduce", left, m, n, r)
				expanded := galoreProjectUpRef(want, proj, left, m, n)
				const rate = 0.000123456
				next := make([]float64, m*n)
				original := matAt(p)
				galoreApply(p, next, got, proj, left, rate)
				for i := range m {
					for j := range n {
						if p.AtF64(i, j) != original[i][j] {
							t.Fatal("pending update mutated weights")
						}
					}
				}
				galoreApply(p, nil, got, proj, left, rate)
				for i := range m {
					for j := range n {
						v := original[i][j] - rate*expanded[i][j]
						if math.Float64bits(next[i*n+j]) != math.Float64bits(v) {
							t.Fatalf("pending weight %d,%d = %g want %g", i, j, next[i*n+j], v)
						}
						if dt == tensor.F32 {
							v = float64(float32(v))
						}
						if math.Float64bits(p.AtF64(i, j)) != math.Float64bits(v) {
							t.Fatalf("weight %d,%d = %g want %g", i, j, p.AtF64(i, j), v)
						}
					}
				}
			})
		}
	}
}

// Compare both triangular walks with the full, ordered Gram product.
// Odd dimensions exercise the center row that belongs to a single worker.
func TestGaLoreGramBits(t *testing.T) {
	for _, shape := range [][2]int{{1, 1}, {5, 7}, {7, 5}, {65, 131}, {131, 65}, {128, 128}} {
		m, n := shape[0], shape[1]
		g := galoreRandG(m, n)
		got := galoreGram(g)
		for i := range got {
			for j := range got {
				var want float64
				if m <= n {
					for k := range n {
						want += g[i][k] * g[j][k]
					}
				} else {
					for k := range m {
						want += g[k][i] * g[k][j]
					}
				}
				if math.Float64bits(got[i][j]) != math.Float64bits(want) {
					t.Fatalf("%dx%d [%d,%d] got %g want %g", m, n, i, j, got[i][j], want)
				}
			}
		}
	}
}

// A transposed view uses the original scalar writeback and matrix projection.
// Compare complete trajectories, including a refresh and stochastic rounding.
func TestGaLoreDenseAndStridedTrajectories(t *testing.T) {
	for _, shape := range []tensor.Shape{{128, 512}, {512, 128}} {
		for _, quant := range []bool{false, true} {
			m, n := shape[0], shape[1]
			dense := tensor.New(tensor.F32, shape)
			view := func() *tensor.Tensor {
				x, err := tensor.New(tensor.F32, tensor.Shape{n, m}).Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			strided := view()
			g, sg := tensor.New(tensor.F32, shape), view()
			makeOpt := func(p *tensor.Tensor) Optimizer {
				if quant {
					return NewQGaLore([]*tensor.Tensor{p}, 0.002, WithQGaLoreRank(16), WithQGaLoreGap(3))
				}
				return NewGaLore([]*tensor.Tensor{p}, 0.002, WithGaLoreRank(16), WithGaLoreGap(3))
			}
			a, b := makeOpt(dense), makeOpt(strided)
			rng := rand.New(rand.NewSource(48))
			for step := range 4 {
				for i := range m {
					for j := range n {
						v := rng.NormFloat64()
						g.SetF64(v, i, j)
						sg.SetF64(v, i, j)
					}
				}
				if err := a.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					t.Fatal(err)
				}
				if err := b.Step(func(*tensor.Tensor) *tensor.Tensor { return sg }); err != nil {
					t.Fatal(err)
				}
				for i := range m {
					for j := range n {
						if math.Float64bits(dense.AtF64(i, j)) != math.Float64bits(strided.AtF64(i, j)) {
							t.Fatalf("%dx%d quantized=%t step=%d [%d,%d] differs", m, n, quant, step, i, j)
						}
					}
				}
			}
		}
	}
}

// Retain the original serial moment expressions as an independent oracle.
// Comparing Q-GaLore with quantization disabled to GaLore alone cannot
// catch an arithmetic change shared by both optimizers.
func TestGaLoreAdamOrder(t *testing.T) {
	const n = 1<<18 + 17
	opt := NewGaLore(nil, 0.001)
	rng := rand.New(rand.NewSource(47))
	ref := galoreState{m: randFlat(rng, n), v: randFlat(rng, n)}
	for i := range ref.v {
		ref.v[i] = math.Abs(ref.v[i])
	}
	m, v := append([]float64(nil), ref.m...), append([]float64(nil), ref.v...)
	for step := 1; step <= 3; step++ {
		red := randFlat(rng, n)
		b1c := 1 - math.Pow(opt.Beta1, float64(step))
		b2c := 1 - math.Pow(opt.Beta2, float64(step))
		want := make([]float64, n)
		for i := range red {
			ref.m[i] = opt.Beta1*ref.m[i] + (1-opt.Beta1)*red[i]
			ref.v[i] = opt.Beta2*ref.v[i] + (1-opt.Beta2)*red[i]*red[i]
			want[i] = (ref.m[i] / b1c) / (math.Sqrt(ref.v[i]/b2c) + opt.Eps)
		}
		galoreAdam(red, m, v, opt.Beta1, opt.Beta2, b1c, b2c, opt.Eps)
		for i := range red {
			if math.Float64bits(m[i]) != math.Float64bits(ref.m[i]) || math.Float64bits(v[i]) != math.Float64bits(ref.v[i]) || math.Float64bits(red[i]) != math.Float64bits(want[i]) {
				t.Fatalf("step %d index %d moments %g,%g update %g want %g,%g,%g", step, i, m[i], v[i], red[i], ref.m[i], ref.v[i], want[i])
			}
		}
	}
}
