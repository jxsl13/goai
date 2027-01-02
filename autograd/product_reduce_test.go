package autograd

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestProductGradient(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu backend")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, dims := range [][2]int{{261, 16}, {521, 512}, {13, 517}, {7, 15}} {
			rows, cols := dims[0], dims[1]
			view := func(seed uint64) *tensor.Tensor {
				p, err := tensor.Randn(dt, seed, tensor.Shape{rows + 2, cols}).Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				return p
			}
			x, g := view(23), view(31)
			for _, special := range []bool{false, true} {
				if special {
					x.SetF64(math.Inf(1), 0, 1)
					g.SetF64(0, 0, 1)
					x.SetF64(math.Float64frombits(0x7ff8abcde1234567), 1, 2)
					x.SetF64(math.Copysign(0, -1), 0, 3)
				}
				full, err := exec1(ctx, backend.OpMul, g, x)
				if err != nil {
					t.Fatal(err)
				}
				for _, shape := range []tensor.Shape{{cols}, {1, cols}} {
					want := bcastReduce(full, shape)
					got, err := productGradient(ctx, g, x, shape)
					if err != nil {
						t.Fatal(err)
					}
					if got.Dtype() != dt || !got.Shape().Equal(shape) {
						t.Fatal("gradient layout")
					}
					for j := range cols {
						idx := tensor.Unravel(j, shape)
						a, b := math.Float64bits(got.AtF64(idx...)), math.Float64bits(want.AtF64(idx...))
						if a != b {
							t.Fatalf("%v %v special=%v col %d got %x want %x", dt, dims, special, j, a, b)
						}
					}
				}
			}
		}
	}
}
