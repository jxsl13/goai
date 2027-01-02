package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestCPUChannelViews(t *testing.T) {
	cpu, ref := cpuBackend(t), backend.Reference()
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, cols := range []int{1, 7, 8, 16, 31, 512, 4096, 4097} {
			const rows = 9
			raw := tensor.Randn(dt, 123, tensor.Shape{rows + 2, cols})
			x, err := raw.Slice(0, 1, 1+rows)
			if err != nil {
				t.Fatal(err)
			}
			x.SetF64(math.Copysign(0, -1), 0, 0)
			x.SetF64(math.Inf(-1), 1, 0)
			for _, offset := range []int{0, 3} {
				// The logical vector ends before the backing storage. Repeating
				// the whole underlying slice would feed poisoned values to row 2.
				data := tensor.Full(dt, tensor.Shape{cols + 7}, math.NaN())
				scale, err := data.Slice(0, offset, offset+cols)
				if err != nil {
					t.Fatal(err)
				}
				for j := range cols {
					scale.SetF64(float64(j%33+1)/-64, j)
				}
				for _, op := range []backend.Op{backend.OpMul, backend.OpAdd, backend.OpSub, backend.OpDiv} {
					for _, pair := range [][2]*tensor.Tensor{{x, scale}, {scale, x}, {x, x}} {
						got := run(t, cpu, op, pair[0], pair[1])
						want := run(t, ref, op, pair[0], pair[1])
						for j := range x.Numel() {
							r, c := j/cols, j%cols
							a, b := got.AtF64(r, c), want.AtF64(r, c)
							if math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
								t.Fatalf("%v %v offset=%d width=%d at %d got %v want %v", dt, op, offset, cols, j, a, b)
							}
						}
					}
				}
			}
		}
	}
}

func TestCPUChannelOffsetInto(t *testing.T) {
	ctx := backend.NewContext().WithBackend(cpuBackend(t))
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		const rows, cols = 137, 513
		raw := tensor.Randn(dt, 22, tensor.Shape{rows + 1, cols})
		x, err := raw.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		dst, err := raw.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		y := tensor.Randn(dt, 32, x.Shape())
		want := run(t, backend.Reference(), backend.OpAdd, x, y)
		if err := backend.ExecuteInto(ctx, backend.OpAdd, []*tensor.Tensor{x, y}, []*tensor.Tensor{dst}, nil); err != nil {
			t.Fatal(err)
		}
		assertEqualExact(t, dst, want, "overlapping offset")
	}
}
