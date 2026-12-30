package autograd_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func compareEmbeddingBits(t *testing.T, got, want *tensor.Tensor) {
	t.Helper()
	if got == nil || want == nil || !got.Shape().Equal(want.Shape()) || got.Dtype() != want.Dtype() {
		t.Fatal("missing or mismatched gradient")
	}
	for i := range got.Numel() {
		idx := tensor.Unravel(i, got.Shape())
		a, b := got.AtF64(idx...), want.AtF64(idx...)
		if math.Float64bits(a) != math.Float64bits(b) {
			t.Fatalf("gradient %v got %x want %x", idx, a, b)
		}
	}
}

// Independent ID allocations, duplicate IDs and intervening operations
// prevent the original sorted, contiguous gather grouping.
func TestSharedEmbeddingGradient(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, act := range []bool{false, true} {
			t.Run(fmt.Sprintf("%v/activation=%t", dt, act), func(t *testing.T) {
				const rows = 19
				const width = 67
				table := tensor.New(dt, tensor.Shape{rows, width})
				for i := range table.Numel() {
					table.SetF64(float64(i%97-48)/31, i/width, i%width)
				}
				cot := tensor.New(dt, tensor.Shape{12, width})
				for i := range cot.Numel() {
					cot.SetF64(float64(i%57-28)/15, i/width, i%width)
				}
				// The first lookup's row contribution is (large + -large)
				// before adding the later lookup's 1. Flattening would lose the 1.
				large := math.Ldexp(1, 55)
				cot.SetF64(large, 0, 0)
				cot.SetF64(-large, 2, 0)
				cot.SetF64(1, 8, 0)
				run := func(consume bool) (*tensor.Tensor, *tensor.Tensor) {
					tape := autograd.NewTapeOn(cpu)
					ctx := tape.Context()
					var parts []*tensor.Tensor
					var first *tensor.Tensor
					for _, values := range [][]float64{{7, 3, 7, 3}, {1, 3, 2, 1}, {7, 4, 0, 2}} {
						storage := tensor.New(dt, tensor.Shape{6})
						for j, v := range values {
							storage.SetF64(v, j+1)
						}
						ids, err := storage.Slice(0, 1, 5)
						if err != nil {
							t.Fatal(err)
						}
						y := mustExec(t, ctx, backend.OpEmbed, table, ids)
						if first == nil {
							first = y
						}
						if act {
							y = mustExec(t, ctx, backend.OpSiLU, y)
						}
						parts = append(parts, y)
					}
					out := mustExec(t, ctx, backend.OpConcat, parts...)
					var err error
					if consume {
						err = tape.BackwardOnceGrad(out, cot, []*tensor.Tensor{table, first})
					} else {
						err = tape.BackwardGrad(out, cot)
					}
					if err != nil {
						t.Fatal(err)
					}
					return tape.Grad(table), tape.Grad(first)
				}
				want, wantFirst := run(false)
				got, gotFirst := run(true)
				compareEmbeddingBits(t, got, want)
				compareEmbeddingBits(t, gotFirst, wantFirst)
				if !act && got.AtF64(7, 0) != 1 {
					t.Fatal("lost node-local reduction order")
				}
			})
		}
	}
}

func TestSharedEmbeddingPreservesExistingCotangent(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		shape := tensor.Shape{5, 3}
		table := tensor.Ones(dt, shape)
		ids := tensor.FromFloat64(tensor.Shape{5}, []float64{1, 2, 1, 3, 2})
		backing := tensor.New(dt, tensor.Shape{7, 3})
		cot, err := backing.Slice(0, 1, 6)
		if err != nil {
			t.Fatal(err)
		}
		for i := range cot.Numel() {
			cot.SetF64(float64(i-6), i/3, i%3)
		}
		cot.SetF64(math.Copysign(0, -1), 0, 0)
		snapshot := cot.Contiguous()
		run := func(consume bool) *tensor.Tensor {
			tape := autograd.NewTapeOn(cpu)
			ctx := tape.Context()
			y := mustExec(t, ctx, backend.OpEmbed, table, ids)
			out := mustExec(t, ctx, backend.OpAdd, table, y)
			if consume {
				if err := tape.BackwardOnceGrad(out, cot, []*tensor.Tensor{table, y, out}); err != nil {
					t.Fatal(err)
				}
				compareEmbeddingBits(t, tape.Grad(y), snapshot)
				compareEmbeddingBits(t, tape.Grad(out), snapshot)
			} else if err := tape.BackwardGrad(out, cot); err != nil {
				t.Fatal(err)
			}
			return tape.Grad(table)
		}
		want := run(false)
		got := run(true)
		compareEmbeddingBits(t, got, want)
		compareEmbeddingBits(t, cot, snapshot)
		if got.Storage() == cot.Storage() {
			t.Fatal("writable table gradient aliases seed")
		}
	}
}

func TestSharedEmbeddingCheckpointSeed(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	table := tensor.Ones(tensor.F32, tensor.Shape{4, 2})
	x := tensor.Full(tensor.F32, table.Shape(), 3)
	ids := tensor.FromFloat32(tensor.Shape{4}, []float32{2, 1, 1, 0})
	cot := tensor.Full(tensor.F32, table.Shape(), 2)
	snapshot := slices.Clone(cot.Storage().F32())
	run := func(consume bool) *tensor.Tensor {
		tape := autograd.NewTapeOn(cpu)
		outs, err := autograd.Checkpoint(tape, func(ctx *backend.Context, in []*tensor.Tensor) ([]*tensor.Tensor, error) {
			a := mustExec(t, ctx, backend.OpEmbed, in[0], in[1])
			b := mustExec(t, ctx, backend.OpEmbed, in[0], in[1])
			return []*tensor.Tensor{in[0], a, b}, nil
		}, table, ids)
		if err != nil {
			t.Fatal(err)
		}
		ctx := tape.Context()
		pair := mustExec(t, ctx, backend.OpAdd, outs[1], outs[2])
		y := mustExec(t, ctx, backend.OpAdd, outs[0], pair)
		loss := mustExec(t, ctx, backend.OpAdd, x, y)
		if consume {
			err = tape.BackwardOnceGrad(loss, cot, []*tensor.Tensor{table, x})
		} else {
			err = tape.BackwardGrad(loss, cot)
		}
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(snapshot, cot.Storage().F32()) || !slices.Equal(snapshot, tape.Grad(x).Storage().F32()) {
			t.Fatal("corrupted aliased sub-tape seed")
		}
		return tape.Grad(table)
	}
	want := run(false)
	compareEmbeddingBits(t, run(true), want)
}

func TestSharedEmbeddingInvalidID(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	table := tensor.Ones(tensor.F32, tensor.Shape{8, 4})
	for bad := range 2 {
		tape := autograd.NewTapeOn(cpu)
		ids := []*tensor.Tensor{tensor.Ones(tensor.F32, tensor.Shape{4}), tensor.Ones(tensor.F32, tensor.Shape{4})}
		a := mustExec(t, tape.Context(), backend.OpEmbed, table, ids[0])
		b := mustExec(t, tape.Context(), backend.OpEmbed, table, ids[1])
		out := mustExec(t, tape.Context(), backend.OpAdd, a, b)
		ids[bad].SetF64(8, 1)
		if err := tape.BackwardOnce(out, []*tensor.Tensor{table}); err == nil || tape.Grad(table) != nil || tape.Len() != 0 {
			t.Fatal("bad ID should fail and clear the walk")
		}
	}
}

// A tied output projection contributes a fresh transpose gradient. The
// subsequent scatter must never overwrite the incoming head cotangent.
func TestTiedEmbeddingGradient(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		const d = 259
		table := tensor.Ones(dt, tensor.Shape{d, d})
		ids := tensor.New(dt, tensor.Shape{d})
		cot := tensor.New(dt, table.Shape())
		for i := range d {
			ids.SetF64(float64((i%13)*7), i)
			for j := range d {
				cot.SetF64(float64((i*37+j*19)%227-113)/71, i, j)
			}
		}
		cot.SetF64(math.Copysign(0, -1), 0, d-1)
		snapshot := tensor.New(dt, cot.Shape())
		if dt == tensor.F32 {
			copy(snapshot.Storage().F32(), cot.Storage().F32())
		} else {
			copy(snapshot.Storage().F64(), cot.Storage().F64())
		}
		run := func(consume bool) *tensor.Tensor {
			tape := autograd.NewTapeOn(cpu)
			ctx := tape.Context()
			lookup := mustExec(t, ctx, backend.OpEmbed, table, ids)
			head := mustExec(t, ctx, backend.OpTranspose, table)
			out := mustExec(t, ctx, backend.OpAdd, lookup, head)
			if consume {
				if err := tape.BackwardOnceGrad(out, cot, []*tensor.Tensor{table, head, lookup}); err != nil {
					t.Fatal(err)
				}
				compareEmbeddingBits(t, tape.Grad(head), snapshot)
				compareEmbeddingBits(t, tape.Grad(lookup), snapshot)
			} else if err := tape.BackwardGrad(out, cot); err != nil {
				t.Fatal(err)
			}
			return tape.Grad(table)
		}
		want := run(false)
		compareEmbeddingBits(t, run(true), want)
		compareEmbeddingBits(t, cot, snapshot)
	}
}
