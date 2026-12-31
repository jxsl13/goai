package autograd_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Reuse one vocabulary across independently embedded prompt segments.
// Interleaved SiLU calls keep the lookups nonadjacent on the tape.
func BenchmarkSharedEmbedding(b *testing.B) { benchSharedEmbedding(b, backend.Default()) }

func benchSharedEmbedding(b *testing.B, be backend.Backend) {
	for _, tc := range []struct {
		vocab, width, tokens, segments int
		activate                       bool
	}{
		{32768, 512, 64, 1, false},
		{32768, 512, 64, 2, false},
		{32768, 512, 64, 8, false},
		{32768, 512, 64, 8, true},
		{8192, 256, 512, 8, true},
		{4096, 128, 16, 32, true},
	} {
		name := fmt.Sprintf("v%d-d%d-t%d-s%d-act%t", tc.vocab, tc.width, tc.tokens, tc.segments, tc.activate)
		b.Run(name, func(b *testing.B) {
			table := tensor.New(tensor.F32, tensor.Shape{tc.vocab, tc.width})
			for i := range table.Storage().F32() {
				table.Storage().F32()[i] = float32(i%251-125) / 64
			}
			ids := make([]*tensor.Tensor, tc.segments)
			for part := range ids {
				x := tensor.New(tensor.F32, tensor.Shape{tc.tokens})
				for i := range tc.tokens {
					x.SetF64(float64((i%31*101+part%3*17)%tc.vocab), i)
				}
				ids[part] = x
			}
			cot := tensor.New(tensor.F32, tensor.Shape{tc.tokens * tc.segments, tc.width})
			for i := range cot.Storage().F32() {
				cot.Storage().F32()[i] = float32(i%239-119) / 64
			}
			run := func() {
				tape := autograd.NewTapeOn(be)
				ctx := tape.Context()
				parts := make([]*tensor.Tensor, len(ids))
				for i, x := range ids {
					y, err := backend.Execute(ctx, backend.OpEmbed, []*tensor.Tensor{table, x}, nil)
					if err != nil {
						b.Fatal(err)
					}
					if tc.activate {
						y, err = backend.Execute(ctx, backend.OpSiLU, y, nil)
						if err != nil {
							b.Fatal(err)
						}
					}
					parts[i] = y[0]
				}
				out := parts[0]
				if len(parts) > 1 {
					z, err := backend.Execute(ctx, backend.OpConcat, parts, nil)
					if err != nil {
						b.Fatal(err)
					}
					out = z[0]
				}
				if err := tape.BackwardOnceGrad(out, cot, []*tensor.Tensor{table}); err != nil {
					b.Fatal(err)
				}
				if tape.Grad(table) == nil {
					b.Fatal("no table gradient")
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

// BenchmarkTiedEmbedding includes the input lookup, tied vocabulary
// projection, cross entropy and the gradient of the shared table.
func BenchmarkTiedEmbedding(b *testing.B) { benchTiedEmbedding(b, backend.Default(), false) }

// BenchmarkTiedProjection measures the same loss and gradient with
// a single projection op and the original table layout.
func BenchmarkTiedProjection(b *testing.B) { benchTiedEmbedding(b, backend.Default(), true) }

func benchTiedEmbedding(b *testing.B, be backend.Backend, direct bool) {
	for _, tc := range []struct{ vocab, width, tokens int }{{8192, 256, 8}, {32768, 512, 16}} {
		b.Run(fmt.Sprintf("v%d-d%d-t%d", tc.vocab, tc.width, tc.tokens), func(b *testing.B) {
			table := tensor.New(tensor.F32, tensor.Shape{tc.vocab, tc.width})
			for i := range table.Storage().F32() {
				table.Storage().F32()[i] = float32(i%251-125) / 1024
			}
			ids := tensor.New(tensor.F32, tensor.Shape{tc.tokens})
			targets := tensor.New(tensor.F32, ids.Shape())
			for i := range tc.tokens {
				ids.SetF64(float64(i%13*101), i)
				targets.SetF64(float64((i+1)%13*101), i)
			}
			run := func() {
				tape := autograd.NewTapeOn(be)
				ctx := tape.Context()
				op := func(kind backend.Op, in ...*tensor.Tensor) *tensor.Tensor {
					y, err := backend.Execute(ctx, kind, in, nil)
					if err != nil {
						b.Fatal(err)
					}
					return y[0]
				}
				x := op(backend.OpEmbed, table, ids)
				var logits *tensor.Tensor
				if direct {
					logits = op(backend.OpTiedProjection, x, table)
				} else {
					head := op(backend.OpTranspose, table)
					logits = op(backend.OpMatMul, x, head)
				}
				loss := op(backend.OpCrossEntropy, logits, targets)
				if err := tape.BackwardOnce(loss, []*tensor.Tensor{table}); err != nil {
					b.Fatal(err)
				}
				if tape.Grad(table) == nil {
					b.Fatal("no table gradient")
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
