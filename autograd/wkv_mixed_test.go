package autograd_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Independent causal softmax, including the distance-weighted decay
// derivative. Accumulate in FP64 so the comparison checks the underlying
// derivative without the old mixed loop's per-addition FP32 rounding.
func causalWKV(k, v, w, u, g *tensor.Tensor, roundEach bool) [4][]float64 {
	n, d := k.Shape()[0], k.Shape()[1]
	result := [4][]float64{make([]float64, n*d), make([]float64, n*d), make([]float64, d), make([]float64, d)}
	weights := make([]float64, n)
	for c := range d {
		for t := range n {
			peak := math.Inf(-1)
			for i := 0; i <= t; i++ {
				z := k.AtF64(i, c)
				if i == t {
					z += u.AtF64(c)
				} else {
					z -= float64(t-1-i) * w.AtF64(c)
				}
				weights[i] = z
				peak = max(peak, z)
			}
			var sum, y float64
			for i := 0; i <= t; i++ {
				weights[i] = math.Exp(weights[i] - peak)
				sum += weights[i]
				y += weights[i] * v.AtF64(i, c)
			}
			y /= sum
			for i := 0; i <= t; i++ {
				dv := g.AtF64(t, c) * (weights[i] / sum)
				dk := dv * (v.AtF64(i, c) - y)
				result[0][i*d+c] += dk
				result[1][i*d+c] += dv
				// Extreme mixed inputs keep the original store after
				// each addition, including the cast to activation dtype.
				if roundEach {
					result[0][i*d+c] = float64(float32(result[0][i*d+c]))
					result[1][i*d+c] = float64(float32(result[1][i*d+c]))
				}
				if i == t {
					result[3][c] += dk
				} else {
					result[2][c] -= float64(t-1-i) * dk
				}
			}
		}
	}
	return result
}

func TestWKVMixedTraining(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for mask := 1; mask < 15; mask++ {
		dt := func(i int) tensor.Dtype {
			if mask&(1<<i) != 0 {
				return tensor.F64
			}
			return tensor.F32
		}
		const d = 19
		for _, n := range []int{1, 37, 129} {
			matrix := func(dtype tensor.Dtype, period int) *tensor.Tensor {
				buf := tensor.Full(dtype, tensor.Shape{n, d + 3}, math.NaN())
				x, err := buf.Slice(1, 1, d+1)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n * d {
					x.SetF64(float64(i*71%period-period/2)/128, i/d, i%d)
				}
				return x
			}
			k, v, g := matrix(dt(0), 251), matrix(dt(1), 239), matrix(dt(0), 233)
			w, u := tensor.New(dt(2), tensor.Shape{d}), tensor.New(dt(3), tensor.Shape{d})
			for j := range d {
				w.SetF64([]float64{0, -0.01, 0.07, 1.3, 9}[j%5], j)
				u.SetF64(float64(j-9)/3, j)
			}
			inputs := []*tensor.Tensor{k, v, w, u}
			tape := autograd.NewTapeOn(cpu)
			y, err := backend.Execute(tape.Context(), backend.OpWKV, inputs, nil)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpWKV, inputs, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i := range n * d {
				if math.Float64bits(y[0].AtF64(i/d, i%d)) != math.Float64bits(ref[0].AtF64(i/d, i%d)) {
					t.Fatalf("mask %d forward element %d", mask, i)
				}
			}
			if err = tape.BackwardOnceGrad(y[0], g, inputs); err != nil {
				t.Fatal(err)
			}
			want := causalWKV(k, v, w, u, g, false)
			for j, x := range inputs {
				grad := tape.Grad(x)
				if grad == nil || grad.Dtype() != x.Dtype() || !grad.Shape().Equal(x.Shape()) {
					t.Fatalf("gradient %d layout", j)
				}
				for i, expected := range want[j] {
					var got float64
					if x.Dtype() == tensor.F32 {
						got = float64(grad.Storage().F32()[i])
						expected = float64(float32(expected))
					} else {
						got = grad.Storage().F64()[i]
					}
					tol := 1e-10
					if x.Dtype() == tensor.F32 {
						tol = 1e-6
					}
					if !(math.Abs(got-expected) <= tol*math.Max(1, math.Abs(expected))) {
						t.Fatalf("mask=%d n=%d grad=%d at %d got %.16g want %.16g", mask, n, j, i, got, expected)
					}
				}
			}
		}
	}
}

// Long prefixes exercise many changes of the running maximum. Extreme
// decays exercise the explicit causal fallback without overflowing scores.
func TestWKVLongAndExtremeDecay(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for _, tc := range []struct {
		n     int
		decay float64
	}{{2048, 11.0 / 512}, {17, 1e20}, {17, -1e20}} {
		n := tc.n
		shape := tensor.Shape{n, 1}
		k, v, g := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
		for i := range n {
			k.SetF64(float64(i*71%251-125)/128, i, 0)
			v.SetF64(float64(i*71%239-119)/128, i, 0)
			g.SetF64(float64(i*71%233-116)/128, i, 0)
		}
		w, u := tensor.Full(tensor.F64, tensor.Shape{1}, tc.decay), tensor.Full(tensor.F64, tensor.Shape{1}, 0.25)
		in := []*tensor.Tensor{k, v, w, u}
		tape := autograd.NewTapeOn(cpu)
		y, err := backend.Execute(tape.Context(), backend.OpWKV, in, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err = tape.BackwardGrad(y[0], g); err != nil {
			t.Fatal(err)
		}
		want := causalWKV(k, v, w, u, g, math.Abs(tc.decay) == 1e20)
		for j, x := range in {
			for i, val := range want[j] {
				var got float64
				if j < 2 {
					got = tape.Grad(x).AtF64(i, 0)
					val = float64(float32(val))
				} else {
					got = tape.Grad(x).AtF64(i)
				}
				if !(math.Abs(got-val) <= 1e-8*math.Max(1, math.Abs(val))) {
					t.Fatalf("decay %g gradient %d at %d got %g want %g", tc.decay, j, i, got, val)
				}
			}
		}
	}
}
