package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkFrozenPrefix measures a complete forward and backward pass
// through a token lookup, projection and rank-eight LoRA layer.
func BenchmarkFrozenPrefix(b *testing.B) {
	benchFrozenPrefix(b, backend.Default())
}

func benchFrozenPrefix(b *testing.B, be backend.Backend) {
	const vocab, d, tokens = 32768, 512, 16
	matrix := func(rows, cols int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		data := x.Storage().F32()
		for i := range data {
			data[i] = float32(i%127-63) / 2048
		}
		return x
	}
	table := matrix(vocab, d)
	proj := matrix(d, d)
	l, err := nn.NewLoRA(matrix(d, d), 8, 16, 42)
	if err != nil {
		b.Fatal(err)
	}
	l.A = matrix(d, 8)
	l.B = matrix(8, d)
	ids := tensor.New(tensor.F32, tensor.Shape{tokens})
	for i := range tokens {
		ids.SetF64(float64(i%13), i)
	}
	for _, tc := range []struct {
		name   string
		params []*tensor.Tensor
	}{
		{"Adapter", l.Params()},
		{"AdapterAndProjection", append(l.Params(), proj)},
		{"All", []*tensor.Tensor{table, proj, l.W, l.A, l.B}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(be)
				ctx := tape.Context()
				x, err := backend.Execute(ctx, backend.OpEmbed, []*tensor.Tensor{table, ids}, nil)
				if err != nil {
					b.Fatal(err)
				}
				h, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x[0], proj}, nil)
				if err != nil {
					b.Fatal(err)
				}
				y, err := l.Forward(ctx, h[0])
				if err != nil {
					b.Fatal(err)
				}
				if err := tape.BackwardOnce(y, tc.params); err != nil {
					b.Fatal(err)
				}
				for _, p := range tc.params {
					if tape.Grad(p) == nil {
						b.Fatal("missing gradient")
					}
				}
			}
		})
	}
}
