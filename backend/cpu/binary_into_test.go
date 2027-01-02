package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestBinaryIntoViews(t *testing.T) {
	cpu := cpuBackend(t)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, op := range []backend.Op{backend.OpAdd, backend.OpMul} {
			if _, ok := cpu.(backend.IntoBackend).IntoKernel(op, dt); !ok {
				t.Fatalf("missing %v/%v", op, dt)
			}
			check := func(a, b, out *tensor.Tensor) {
				t.Helper()
				want := run(t, backend.Reference(), op, a, b)
				if err := backend.ExecuteInto(ctx, op, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
				for j := range out.Numel() {
					idx := tensor.Unravel(j, out.Shape())
					x, y := math.Float64bits(out.AtF64(idx...)), math.Float64bits(want.AtF64(idx...))
					if x != y {
						t.Fatalf("%v %v %v %v at %d got %x want %x", op, dt, a.Shape(), b.Shape(), j, x, y)
					}
				}
			}
			for _, cols := range []int{16, 513, 2048} {
				const rows = 71
				raw := tensor.Randn(dt, 123, tensor.Shape{rows + 1, cols})
				x, err := raw.Slice(0, 1, 1+rows)
				if err != nil {
					t.Fatal(err)
				}
				out, err := raw.Slice(0, 0, rows)
				if err != nil {
					t.Fatal(err)
				}
				row, err := raw.Slice(0, 0, 1)
				if err != nil {
					t.Fatal(err)
				}
				row.SetF64(math.NaN(), 0, 1)
				last := raw.AtF64(rows, 0)
				check(x, row, out)
				if raw.AtF64(rows, 0) != last {
					t.Fatal("invalid trailing storage")
				}
				other := tensor.Randn(dt, 51, out.Shape())
				check(out, other, out)
				check(other, out, out)
				check(row, other, out)
				check(out, tensor.Ones(dt, tensor.Shape{rows, 1}), out)
			}
			check(tensor.Ones(dt, tensor.Shape{4, 1, 7}), tensor.Ones(dt, tensor.Shape{1, 5, 1}), tensor.New(dt, tensor.Shape{4, 5, 7}))
			check(tensor.Ones(dt, tensor.Shape{0, 7}), tensor.Ones(dt, tensor.Shape{7}), tensor.New(dt, tensor.Shape{0, 7}))
			data := make([]float32, 66001)
			if dt == tensor.F32 {
				for i := range data {
					data[i] = float32(i % 43)
				}
				a := tensor.WrapFloat32(tensor.Shape{66000}, data[:66000])
				dst := tensor.WrapFloat32(tensor.Shape{66000}, data[1:])
				check(a, tensor.Full(dt, a.Shape(), .5), dst)
			}
		}
	}
}

func TestBinaryIntoValidation(t *testing.T) {
	ctx := backend.NewContext().WithBackend(cpuBackend(t))
	x := tensor.Ones(tensor.F32, tensor.Shape{3, 3})
	view, _ := x.Transpose(0, 1)
	offset, _ := tensor.New(tensor.F32, tensor.Shape{4, 3}).Slice(0, 1, 4)
	for _, op := range []backend.Op{backend.OpMul, backend.OpAdd} {
		for _, out := range []*tensor.Tensor{nil, view, offset, tensor.New(tensor.F32, tensor.Shape{9}), tensor.New(tensor.F16, x.Shape())} {
			if err := backend.ExecuteInto(ctx, op, []*tensor.Tensor{x, x}, []*tensor.Tensor{out}, nil); err == nil {
				t.Fatal("accepted invalid destination")
			}
		}
	}
}

func TestBinaryIntoTape(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		x := tensor.Full(dt, tensor.Shape{64, 512}, .5)
		w := tensor.Full(dt, tensor.Shape{512}, .25)
		dst := tensor.New(dt, x.Shape())
		for i := 1; i <= 2; i++ {
			tape := autograd.NewTapeOn(cpuBackend(t))
			if err := backend.ExecuteInto(tape.Context(), backend.OpMul, []*tensor.Tensor{x, w}, []*tensor.Tensor{dst}, nil); err != nil {
				t.Fatal(err)
			}
			if err := tape.BackwardOnceGrad(dst, tensor.Full(dt, dst.Shape(), float64(i)), []*tensor.Tensor{x, w}); err != nil {
				t.Fatal(err)
			}
			if tape.Grad(x).AtF64(0, 1) != .25*float64(i) || tape.Grad(w).AtF64(1) != 32*float64(i) {
				t.Fatal("wrong activation or scale gradient")
			}
		}
	}
}
