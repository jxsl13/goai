package autograd_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Recompute the serial FP64 adjoint directly from the definition. This
// oracle retains every time step and accumulates channels in index order.
func selectiveOracle(in []*tensor.Tensor, g *tensor.Tensor) [][]float64 {
	u, delta, a, b, c := in[0], in[1], in[2], in[3], in[4]
	l, d, n := u.Shape()[0], u.Shape()[1], a.Shape()[1]
	result := make([][]float64, len(in))
	for j, x := range in {
		result[j] = make([]float64, x.Numel())
	}
	for j := range d {
		for k := range n {
			h := make([]float64, l+1)
			for i := range l {
				dt := delta.AtF64(i, j)
				h[i+1] = math.Exp(dt*a.AtF64(j, k))*h[i] + dt*b.AtF64(i, k)*u.AtF64(i, j)
			}
			var carry float64
			for i := l - 1; i >= 0; i-- {
				dt, x, gy := delta.AtF64(i, j), u.AtF64(i, j), g.AtF64(i, j)
				decay := math.Exp(dt * a.AtF64(j, k))
				dh := carry + gy*c.AtF64(i, k)
				result[0][i*d+j] += dh * dt * b.AtF64(i, k)
				result[1][i*d+j] += dh * (h[i]*a.AtF64(j, k)*decay + b.AtF64(i, k)*x)
				result[2][j*n+k] += dh * h[i] * dt * decay
				result[3][i*n+k] += dh * dt * x
				result[4][i*n+k] += gy * h[i+1]
				carry = dh * decay
			}
		}
		if len(in) == 6 {
			for i := l - 1; i >= 0; i-- {
				result[0][i*d+j] += in[5].AtF64(j) * g.AtF64(i, j)
				result[5][j] += u.AtF64(i, j) * g.AtF64(i, j)
			}
		}
	}
	return result
}

func TestSSMMixedTraining(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for _, size := range [][3]int{{0, 7, 3}, {4, 0, 5}, {5, 7, 0}, {5, 7, 3}, {39, 57, 17}} {
		l, d, n := size[0], size[1], size[2]
		for arity := 5; arity <= 6; arity++ {
			for mask := 1; mask < (1<<arity)-1; mask++ {
				if l > 5 && mask != 4 && mask != 5 && mask != 9 && mask != 36 && mask != 42 {
					continue
				}
				dtype := func(index int) tensor.Dtype {
					if mask&(1<<index) != 0 {
						return tensor.F64
					}
					return tensor.F32
				}
				matrix := func(index, rows, cols, shift int) *tensor.Tensor {
					buf := tensor.Full(dtype(index), tensor.Shape{rows, cols + 3}, math.NaN())
					x, err := buf.Slice(1, 1, 1+cols)
					if err != nil {
						t.Fatal(err)
					}
					for i := range x.Numel() {
						x.SetF64(float64((i*71+index*3)%29+shift)/64, i/cols, i%cols)
					}
					return x
				}
				in := []*tensor.Tensor{matrix(0, l, d, -14), matrix(1, l, d, 1), matrix(2, d, n, -32), matrix(3, l, n, -14), matrix(4, l, n, -14)}
				if arity == 6 {
					skip := tensor.New(dtype(5), tensor.Shape{d})
					for j := range d {
						skip.SetF64(float64(j-3)/32, j)
					}
					in = append(in, skip)
				}
				g := matrix(0, l, d, -9)
				ref, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpSSM, in, nil)
				if err != nil {
					t.Fatal(err)
				}
				tape := autograd.NewTapeOn(cpu)
				y, err := backend.Execute(tape.Context(), backend.OpSSM, in, nil)
				if err != nil {
					t.Fatal(err)
				}
				for i := range l * d {
					got, want := y[0].AtF64(i/d, i%d), ref[0].AtF64(i/d, i%d)
					if math.Float64bits(got) != math.Float64bits(want) {
						t.Fatalf("mask=%d shape=%v forward %d got %x want %x", mask, size, i, got, want)
					}
				}
				if err = tape.BackwardOnceGrad(y[0], g, in); err != nil {
					t.Fatal(err)
				}
				want := selectiveOracle(in, g)
				for j, x := range in {
					grad := tape.Grad(x)
					if grad == nil || !grad.Shape().Equal(x.Shape()) || grad.Dtype() != x.Dtype() {
						t.Fatalf("mask %d gradient %d layout", mask, j)
					}
					for i, v := range want[j] {
						var got, tol float64
						if x.Dtype() == tensor.F32 {
							got = float64(grad.Storage().F32()[i])
							tol = 1e-6
						} else {
							got = grad.Storage().F64()[i]
							tol = 1e-10
						}
						if !(math.Abs(got-v) <= tol*math.Max(1, math.Abs(v))) {
							t.Fatalf("mask=%d shape=%v gradient %d[%d] got %g want %g", mask, size, j, i, got, v)
						}
					}
				}
			}
		}
	}
}
