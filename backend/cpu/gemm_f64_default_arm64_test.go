//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestDefaultARM64F64MatMulMatchesScalarBits(t *testing.T) {
	for _, scenario := range []struct {
		name      string
		m, k, n   int
		nonfinite bool
	}{
		{name: "full tiles", m: 64, k: 64, n: 64},
		{name: "uneven tiles", m: 65, k: 67, n: 69},
		{name: "NaN payload replay", m: 65, k: 67, n: 69, nonfinite: true},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			m, k, n := scenario.m, scenario.k, scenario.n
			a, b := tensor.New(tensor.F64, tensor.Shape{m, k}), tensor.New(tensor.F64, tensor.Shape{k, n})
			x, w := a.Storage().F64(), b.Storage().F64()
			rng := rand.New(rand.NewPCG(19, 51))
			for i := range x {
				x[i] = rng.Float64() - 0.5
			}
			for i := range w {
				w[i] = rng.Float64() - 0.5
			}
			x[0], w[0] = math.Float64frombits(0x8000000000000000), math.SmallestNonzeroFloat64
			if scenario.nonfinite {
				x[1] = math.Float64frombits(0x7ff8000000000123)
				w[n] = math.Float64frombits(0x7ff8000000000456)
				x[k], w[1] = math.Inf(1), 0
			}
			want := make([]float64, m*n)
			gemmF64BandPortable(x, w, want, 0, m, k, n)

			ctx := backend.NewContext().WithBackend(std)
			out := tensor.Full(tensor.F64, tensor.Shape{m, n}, 77)
			if err := backend.ExecuteInto(ctx, backend.OpMatMul, []*tensor.Tensor{a, b}, []*tensor.Tensor{out}, nil); err != nil {
				t.Fatal(err)
			}
			for i, got := range out.Storage().F64() {
				if math.Float64bits(got) != math.Float64bits(want[i]) {
					t.Fatalf("output[%d] = %016x, want %016x", i, math.Float64bits(got), math.Float64bits(want[i]))
				}
			}
		})
	}
}
