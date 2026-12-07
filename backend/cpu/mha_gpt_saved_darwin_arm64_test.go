//go:build cgo && goexperiment.simd

package cpu

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestGPTAttentionScopeExactAndReleased(t *testing.T) {
	for _, shape := range [][2]int{{1024, 2}, {3072, 8}, {4096, 2}, {4096, 8}} {
		seq, heads := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", seq, heads), func(t *testing.T) {
			testGPTAttentionScopeExactAndReleased(t, seq, heads)
		})
	}
}

func testGPTAttentionScopeExactAndReleased(t *testing.T, seq, heads int) {
	t.Helper()
	const dk = 64
	const budget = 320 << 20
	base := backend.NewContext().WithBackend(std)
	scoped, closeScope := std.GPTAttentionScope(base, seq, budget)
	if scoped == nil {
		t.Skip("requires native M2 Accelerate")
	}
	defer closeScope()
	state := scoped.(*gptAttentionBackend)
	ctx := base.WithBackend(scoped)
	data := frozenMhaInputs(t, frozenMhaCase{seq: seq, heads: heads, kvHeads: heads, dk: dk, causal: true})
	attrs := backend.AttnAttrs{Heads: heads, Causal: true}
	exec := func(ctx *backend.Context, op backend.Op, in []*tensor.Tensor) []*tensor.Tensor {
		t.Helper()
		out, err := backend.Execute(ctx, op, in, attrs)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	exact := func(want, got *tensor.Tensor) {
		t.Helper()
		a, b := want.Storage().F32(), got.Storage().F32()
		for i, value := range a {
			if math.Float32bits(value) != math.Float32bits(b[i]) {
				t.Fatalf("element %d = %g, want %g", i, b[i], value)
			}
		}
	}
	exact(exec(base, backend.OpMHA, data[:3])[0], exec(ctx, backend.OpMHA, data[:3])[0])
	if len(state.saved) != 1 || state.elements == 0 || state.elements*4 > budget {
		t.Fatalf("retained %d entries with %d elements", len(state.saved), state.elements)
	}
	wantHeap := seq != 4096 || heads != 8
	if state.UsesHeapAttentionStorage() != wantHeap {
		t.Fatalf("scope uses heap storage = %v, want %v", state.UsesHeapAttentionStorage(), wantHeap)
	}
	want, got := exec(base, backend.OpMHABackward, data), exec(ctx, backend.OpMHABackward, data)
	for i := range want {
		exact(want[i], got[i])
	}
	if len(state.saved) != 0 || state.elements != 0 || state.UsesHeapAttentionStorage() {
		t.Fatal("backward kept a retained probability buffer")
	}

	limited, closeLimited := std.GPTAttentionScope(base, seq, 1024)
	if limited == nil {
		t.Fatal("expected scoped backend for nonzero budget")
	}
	defer closeLimited()
	exact(exec(base, backend.OpMHA, data[:3])[0], exec(base.WithBackend(limited), backend.OpMHA, data[:3])[0])
	limitedState := limited.(*gptAttentionBackend)
	if limitedState.elements != 0 || limitedState.UsesHeapAttentionStorage() {
		t.Fatal("forward retained probabilities beyond its memory budget")
	}

	// A forward stopped before backward still releases the scope's buffers.
	exec(ctx, backend.OpMHA, data[:3])
	closeScope()
	if len(state.saved) != 0 || state.elements != 0 || state.UsesHeapAttentionStorage() {
		t.Fatal("scope cleanup kept a retained probability buffer")
	}
}

func TestGPTAttentionScopeRetainsCausalSuffix(t *testing.T) {
	for _, seq := range []int{1024, 4096} {
		t.Run(fmt.Sprint(seq), func(t *testing.T) {
			const heads, dk, bandRows = 2, 64, mhaBwdBandRows
			// Cache the last two bands exactly, across both heads.
			budget := heads * bandRows * (2*seq - bandRows) * 4
			base := backend.NewContext().WithBackend(std)
			scoped, closeScope := std.GPTAttentionScope(base, seq, budget)
			if scoped == nil {
				t.Skip("requires native M2 Accelerate")
			}
			defer closeScope()

			inputs := frozenMhaInputs(t, frozenMhaCase{seq: seq, heads: heads, kvHeads: heads, dk: dk, causal: true})
			attrs := backend.AttnAttrs{Heads: heads, Causal: true}
			ctx := base.WithBackend(scoped)
			exec := func(ctx *backend.Context, op backend.Op, in []*tensor.Tensor) []*tensor.Tensor {
				t.Helper()
				out, err := backend.Execute(ctx, op, in, attrs)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			want := exec(base, backend.OpMHA, inputs[:3])
			got := exec(ctx, backend.OpMHA, inputs[:3])
			frozenMhaCompareGradient(t, "forward", got[0], want[0])

			state := scoped.(*gptAttentionBackend)
			if len(state.saved) != 1 || state.elements*4 != budget || state.UsesHeapAttentionStorage() {
				t.Fatalf("retained %d buffers using %d bytes, want one mapped buffer of %d bytes",
					len(state.saved), state.elements*4, budget)
			}
			for _, saved := range state.saved {
				first := seq - 2*bandRows
				if saved.complete() || saved.hasRows(first-1) || !saved.hasRows(first) {
					t.Fatalf("retained suffix starts at %d, want %d", saved.firstBand*bandRows, first)
				}
				last, width := saved.rows(heads-1, seq-bandRows, bandRows)
				if width != seq || len(last) != bandRows*seq {
					t.Fatalf("last band length and stride = %d and %d", len(last), width)
				}
			}

			want = exec(base, backend.OpMHABackward, inputs)
			got = exec(ctx, backend.OpMHABackward, inputs)
			for i, name := range []string{"dQ", "dK", "dV"} {
				frozenMhaCompareGradient(t, name, got[i], want[i])
			}
			if len(state.saved) != 0 || state.elements != 0 {
				t.Fatal("backward kept a partial cache")
			}
		})
	}
}
