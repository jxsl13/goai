package cpu_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkShortWideF64MatMul includes one four-row tile, remainder rows,
// a ragged vocabulary width, and the neighbouring two-tile dispatch.
func BenchmarkShortWideF64MatMul(b *testing.B) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	for _, shape := range [][3]int{
		{4, 64, 1024}, {4, 32, 4097}, {4, 32, 32769}, {5, 32, 8193},
		{6, 64, 4096}, {7, 32, 32769}, {4, 1, 65536}, {8, 32, 4096},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		b.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(b *testing.B) {
			a := bench.RandF64(tensor.Shape{m, k}, 1)
			weights := bench.RandF64(tensor.Shape{k, n}, 2)
			inputs := []*tensor.Tensor{a, weights}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := backend.Execute(ctx, backend.OpMatMul, inputs, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
