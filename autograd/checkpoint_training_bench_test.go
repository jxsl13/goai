package autograd_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// A residual projection and a rank-eight adapter share the token lookup.
// The split version exposes both activations at the checkpoint boundary.
func checkpointBase(ctx *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	x, err := backend.Execute(ctx, backend.OpEmbed, in[:2], nil)
	if err != nil {
		return nil, err
	}
	h, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{x[0], in[2]}, nil)
	if err != nil {
		return nil, err
	}
	y, err := backend.Execute(ctx, backend.OpSiLU, h, nil)
	if err != nil {
		return nil, err
	}
	base, err := backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{y[0], x[0]}, nil)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{x[0], base[0]}, nil
}

func checkpointAdapter(ctx *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	low, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{in[0], in[2]}, nil)
	if err != nil {
		return nil, err
	}
	delta, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{low[0], in[3]}, nil)
	if err != nil {
		return nil, err
	}
	return backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{in[1], delta[0]}, nil)
}

func checkpointBlock(ctx *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	base, err := checkpointBase(ctx, in[:3])
	if err != nil {
		return nil, err
	}
	return checkpointAdapter(ctx, []*tensor.Tensor{base[0], base[1], in[3], in[4]})
}

func runCheckpointBlock(tape *autograd.Tape, mode string, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	switch mode {
	case "plain":
		return checkpointBlock(tape.Context(), in)
	case "whole":
		return autograd.Checkpoint(tape, checkpointBlock, in...)
	default:
		base, err := autograd.Checkpoint(tape, checkpointBase, in[:3]...)
		if err != nil {
			return nil, err
		}
		return autograd.Checkpoint(tape, checkpointAdapter, base[0], base[1], in[3], in[4])
	}
}

func checkpointFixture(vocab, d, tokens int) []*tensor.Tensor {
	matrix := func(rows, cols int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(i%127-63) / 2048
		}
		return x
	}
	ids := tensor.New(tensor.F32, tensor.Shape{tokens})
	for i := range tokens {
		ids.SetF64(float64(i%13), i)
	}
	return []*tensor.Tensor{matrix(vocab, d), ids, matrix(d, d), matrix(d, 8), matrix(8, d)}
}

func BenchmarkCheckpointAdapter(b *testing.B) { benchCheckpointAdapter(b, backend.Default()) }

func benchCheckpointAdapter(b *testing.B, be backend.Backend) {
	for _, tokens := range []int{16, 256} {
		in := checkpointFixture(32768, 512, tokens)
		cot := tensor.Ones(tensor.F32, tensor.Shape{tokens, 512})
		for _, mode := range []string{"plain", "whole", "split"} {
			for _, tc := range []struct {
				name   string
				params []*tensor.Tensor
			}{
				{"adapter", in[3:]}, {"projection", in[2:]}, {"all", []*tensor.Tensor{in[0], in[2], in[3], in[4]}},
			} {
				b.Run(fmt.Sprintf("%d-%s-%s", tokens, mode, tc.name), func(b *testing.B) {
					run := func() {
						tape := autograd.NewTapeOn(be)
						y, err := runCheckpointBlock(tape, mode, in)
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnceGrad(y[0], cot, tc.params); err != nil {
							b.Fatal(err)
						}
						for _, x := range tc.params {
							if tape.Grad(x) == nil {
								b.Fatal("missing gradient")
							}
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
}

func checkpointIA3(ctx *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	return backend.Execute(ctx, backend.OpIA3, in, nil)
}

// BenchmarkIA3Training includes forward, replay where requested, and
// backward through a learned per-feature activation rescaling.
func BenchmarkIA3Training(b *testing.B) {
	for _, shape := range []tensor.Shape{{16, 4096}, {256, 4096}, {512, 11008}} {
		matrix := func(s tensor.Shape, k int) *tensor.Tensor {
			x := tensor.New(tensor.F32, s)
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%k-k/2) / 128
			}
			return x
		}
		x, scale, cot := matrix(shape, 251), matrix(tensor.Shape{shape[1]}, 127), matrix(shape, 239)
		for _, mode := range []string{"plain", "checkpoint"} {
			for _, tc := range []struct {
				name   string
				params []*tensor.Tensor
			}{
				{"scale", []*tensor.Tensor{scale}}, {"activation", []*tensor.Tensor{x}}, {"both", []*tensor.Tensor{x, scale}},
			} {
				b.Run(fmt.Sprintf("%dx%d-%s-%s", shape[0], shape[1], mode, tc.name), func(b *testing.B) {
					run := func() {
						tape := autograd.NewTape()
						var y []*tensor.Tensor
						var err error
						if mode == "checkpoint" {
							y, err = autograd.Checkpoint(tape, checkpointIA3, x, scale)
						} else {
							y, err = checkpointIA3(tape.Context(), []*tensor.Tensor{x, scale})
						}
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnceGrad(y[0], cot, tc.params); err != nil {
							b.Fatal(err)
						}
						for _, p := range tc.params {
							if tape.Grad(p) == nil {
								b.Fatal("missing gradient")
							}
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
}
