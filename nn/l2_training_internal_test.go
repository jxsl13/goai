package nn

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestL2TrainingParity(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, shape := range []tensor.Shape{{1, 2}, {13, 17}, {2, 3, 7}, {257, 129}} {
				matrix := func(salt int) *tensor.Tensor {
					padded := append(tensor.Shape(nil), shape...)
					last := len(shape) - 1
					padded[last] += 2
					x, err := tensor.Full(dt, padded, math.NaN()).Slice(last, 1, 1+shape[last])
					if err != nil {
						t.Fatal(err)
					}
					for i := range x.Numel() {
						v := float64((i*71+salt)%251-125) / 257
						if salt == 3 && i < shape[last] {
							v = 0
						}
						x.SetF64(v, tensor.Unravel(i, shape)...)
					}
					return x
				}
				x, seed := matrix(3), matrix(31)
				for _, eps := range []float64{0, 1e-12, 1e-6} {
					run := func(fuse, once bool) []*tensor.Tensor {
						tape := autograd.NewTapeOn(be)
						ctx := tape.Context()
						if !fuse {
							ctx = ctx.WithOpBackend(backend.OpMul, backend.CPU)
						}
						y, err := qkL2NormalizeLastAxis(ctx, x, eps)
						if err != nil {
							t.Fatal(err)
						}
						if fuse && tape.Len() != 1 || !fuse && tape.Len() != 5 {
							t.Fatalf("unexpected tape length %d", tape.Len())
						}
						if once {
							err = tape.BackwardOnceGrad(y, seed, []*tensor.Tensor{x})
						} else {
							err = tape.BackwardGrad(y, seed)
						}
						if err != nil {
							t.Fatal(err)
						}
						return []*tensor.Tensor{y, tape.Grad(x)}
					}
					want := run(false, false)
					for _, once := range []bool{false, true} {
						for j, got := range run(true, once) {
							if got == nil || got.Dtype() != dt || !got.Shape().Equal(shape) {
								t.Fatal("incorrect output metadata")
							}
							for i := range got.Numel() {
								c := tensor.Unravel(i, shape)
								a, b := got.AtF64(c...), want[j].AtF64(c...)
								if math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
									t.Fatalf("%v %v %v eps=%g once=%t output %d at %v got %g want %g", name, dt, shape, eps, once, j, c, a, b)
								}
							}
						}
					}
				}
			}
		}
	}
}

func TestL2TrainingGuards(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	x := tensor.Ones(tensor.F32, tensor.Shape{4, 5})
	tape := autograd.NewTapeOn(cpu, autograd.WithAnomalyDetection())
	if _, err := qkL2NormalizeLastAxis(tape.Context(), x, 1e-6); err != nil || tape.Len() != 5 {
		t.Fatalf("anomaly tape lost intermediates: %v", err)
	}
	for _, name := range []backend.Name{backend.CPU, backend.Ref} {
		be, _ := backend.Get(name)
		ctx := backend.NewContext().WithBackend(be)
		for _, in := range [][]*tensor.Tensor{{x}, {x, x.Cast(tensor.F64)}, {x, tensor.Ones(tensor.F32, tensor.Shape{5, 4})}, {x, x, x}} {
			if _, err := backend.Execute(ctx, backend.OpL2NormalizeBackward, in, nil); err == nil {
				t.Fatal("accepted invalid L2 gradient operands")
			}
		}
	}
}
