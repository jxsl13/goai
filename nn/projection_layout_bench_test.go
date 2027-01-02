package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
)

// Reuse destination storage to isolate packing and matrix work.
func BenchmarkProjectionLayout(b *testing.B) {
	ctx := backend.NewContext()
	for _, size := range [][3]int{
		{32, 128, 384}, {128, 256, 768}, {128, 512, 1536}, {128, 1536, 512},
		{256, 128, 768}, {512, 128, 1536}, {1536, 128, 512}, {512, 512, 512},
		{1024, 256, 32}, {512, 512, 128}, {32, 4096, 128}, {128, 128, 4096},
	} {
		m, k, n := size[0], size[1], size[2]
		for _, layout := range []string{"dense", "left", "right"} {
			b.Run(fmt.Sprintf("%s-%dx%dx%d", layout, m, k, n), func(b *testing.B) {
				operand := func(rows, cols int, tr bool) *tensor.Tensor {
					if tr {
						rows, cols = cols, rows
					}
					x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
					for i := range x.Storage().F32() {
						x.Storage().F32()[i] = float32(i%251-125) / 256
					}
					if !tr {
						return x
					}
					y, err := x.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
					return y
				}
				inputs := []*tensor.Tensor{operand(m, k, layout == "left"), operand(k, n, layout == "right")}
				outputs := []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{m, n})}
				run := func() {
					if err := backend.ExecuteInto(ctx, backend.OpMatMul, inputs, outputs, nil); err != nil {
						b.Fatal(err)
					}
				}
				run()
				b.ReportAllocs()
				for b.Loop() {
					run()
				}
			})
		}
	}
}
