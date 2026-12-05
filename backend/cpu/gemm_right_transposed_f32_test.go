//go:build !(amd64 && goexperiment.simd) && !(arm64 && goexperiment.simd)

package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestShortF32MatrixViewsMatchMaterialized(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	const k, n = 67, 133
	for _, m := range []int{1, 2} {
		a := tensor.Randn(tensor.F32, 7, tensor.Shape{m, k})
		weights := tensor.Randn(tensor.F32, 11, tensor.Shape{n + 1, k + 3})
		view, err := weights.Slice(0, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		view, err = view.Slice(1, 2, k+2)
		if err != nil {
			t.Fatal(err)
		}
		b, err := view.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		dst := tensor.New(tensor.F32, tensor.Shape{m, n})
		// Finite and NaN results both follow the portable materialized kernel.
		for _, bad := range []bool{false, true} {
			if bad {
				a.Storage().F32()[5] = math.Float32frombits(0xffc00037)
				b.SetF64(float64(math.Float32frombits(0x7fc00192)), 6, 12)
			}
			want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, b.Contiguous()}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{dst}, nil); err != nil {
				t.Fatal(err)
			}
			for i, v := range want[0].Storage().F32() {
				got := dst.Storage().F32()[i]
				if math.Float32bits(got) != math.Float32bits(v) {
					t.Fatalf("m=%d, lane %d = %08x, want %08x", m, i, math.Float32bits(got), math.Float32bits(v))
				}
			}
		}
	}
}
