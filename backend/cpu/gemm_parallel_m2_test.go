//go:build darwin && arm64 && goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestParallelCheckpointMatMulMatchesSerialM2(t *testing.T) {
	for _, tc := range []struct {
		name string
		rows int
	}{
		{"two_rows", 2},
		{"four_rows", 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if !std.ParallelMatMul(tc.rows) {
				t.Skip("concurrent short checkpoint projections unavailable")
			}
			ctx := backend.NewContext().WithBackend(std).WithOpBackend(backend.OpMatMul, backend.CPU)
			x := tensor.Randn(tensor.F32, 99, tensor.Shape{tc.rows, 576})
			var weights [3]*tensor.Tensor
			for i, n := range []int{576, 192, 1536} {
				rows := tensor.Randn(tensor.F32, uint64(i+1), tensor.Shape{n, 576})
				w, err := rows.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				weights[i] = w
			}
			for rep := 0; rep < 4; rep++ {
				out, handled, err := backend.TryParallelMatMul(ctx, x, weights[:]...)
				if !handled || err != nil {
					t.Fatalf("concurrent projections: handled=%v, error=%v", handled, err)
				}
				for i, got := range out {
					want, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x, weights[i]}, nil)
					if err != nil {
						t.Fatal(err)
					}
					for j, v := range want[0].Storage().F32() {
						if bits := math.Float32bits(got.Storage().F32()[j]); bits != math.Float32bits(v) {
							t.Fatalf("projection %d at %d = %08x, serial = %08x", i, j, bits, math.Float32bits(v))
						}
					}
				}
			}
		})
	}
}
