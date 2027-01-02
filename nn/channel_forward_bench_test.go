package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkChannelForward(b *testing.B) {
	ctx := backend.NewContext()
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range []tensor.Shape{{4096, 16}, {1024, 512}, {512, 2048}} {
			for _, kind := range []string{"Scale", "Offset", "Mask", "OffsetMask", "Bias"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					rows, cols := shape[0], shape[1]
					start := 0
					if kind == "Offset" || kind == "OffsetMask" {
						start = 1
					}
					raw := tensor.New(dt, tensor.Shape{rows + start, cols})
					for i := range raw.Numel() {
						raw.SetF64(float64(i%251-125)/256, i/cols, i%cols)
					}
					x, err := raw.Slice(0, start, rows+start)
					if err != nil {
						b.Fatal(err)
					}
					y := tensor.Full(dt, tensor.Shape{cols}, .75)
					if kind == "Mask" || kind == "OffsetMask" {
						y = tensor.Full(dt, shape, .75)
					}
					op := backend.OpMul
					if kind == "Bias" {
						op = backend.OpAdd
					}
					inputs := []*tensor.Tensor{x, y}
					b.ReportAllocs()
					for b.Loop() {
						if _, err := backend.Execute(ctx, op, inputs, nil); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
