package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestGPTAttentionScopeF64RetainsExactRows(t *testing.T) {
	const seq, heads, kvHeads = 131, 4, 2
	for _, scenario := range []struct {
		name      string
		dk, rows  int
		nonfinite bool
	}{
		{name: "full native-width group", dk: 64, rows: seq},
		{name: "partial scalar-width group", dk: 36, rows: 4},
		{name: "below one group", dk: 64},
		{name: "nonfinite replay", dk: 64, rows: seq, nonfinite: true},
	} {
		t.Run(scenario.name, func(t *testing.T) {
			base := backend.NewContext().WithBackend(std)
			first := seq - scenario.rows
			wantCells := heads * (mhaCausalRowOffset(seq) - mhaCausalRowOffset(first))
			budget := max(wantCells, seq)*8 + 5
			scoped, close := std.GPTAttentionScopeF64(base, seq, budget)
			if scoped == nil {
				t.Fatal("expected scoped backend")
			}
			defer close()
			state := scoped.(*gptAttentionF64Backend)
			ctx := base.WithBackend(scoped)
			rng := rand.New(rand.NewPCG(45, 93))
			input := func(width int) *tensor.Tensor {
				x := tensor.New(tensor.F64, tensor.Shape{seq, width})
				for i := range x.Storage().F64() {
					x.Storage().F64()[i] = rng.Float64() - 0.5
				}
				return x
			}
			dk := scenario.dk
			q, k, v, g := input(heads*dk), input(kvHeads*dk), input(kvHeads*dk), input(heads*dk)
			if scenario.nonfinite {
				q.Storage().F64()[0] = math.Float64frombits(0x7ff8000000000034)
				wantCells = 0
			}
			in := []*tensor.Tensor{q, k, v, g}
			attrs := backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: true}.WithDefaults()
			exec := func(ctx *backend.Context, op backend.Op, in []*tensor.Tensor) []*tensor.Tensor {
				t.Helper()
				out, err := backend.Execute(ctx, op, in, attrs)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			equal := func(want, got *tensor.Tensor) {
				t.Helper()
				b := got.Storage().F64()
				for i, value := range want.Storage().F64() {
					if math.Float64bits(b[i]) != math.Float64bits(value) {
						t.Fatalf("element %d = %016x, want %016x", i, math.Float64bits(b[i]), math.Float64bits(value))
					}
				}
			}

			equal(exec(base, backend.OpMHA, in[:3])[0], exec(ctx, backend.OpMHA, in[:3])[0])
			saved := state.saved[gptAttentionKey{q, k, v, attrs}]
			if wantCells == 0 {
				if saved != nil {
					t.Fatal("unexpected saved probabilities")
				}
			} else if saved == nil || cap(saved.data) != wantCells || saved.firstRow != first {
				t.Fatal("saved rows differ from the budgeted causal suffix")
			}
			if state.remaining != budget/8-wantCells {
				t.Fatalf("remaining cells = %d, want %d", state.remaining, budget/8-wantCells)
			}
			want, got := exec(base, backend.OpMHABackward, in), exec(ctx, backend.OpMHABackward, in)
			for i := range want {
				equal(want[i], got[i])
			}
			if len(state.saved) != 0 || state.remaining != budget/8 {
				t.Fatal("backward kept a retained probability buffer")
			}
			exec(ctx, backend.OpMHA, in[:3])
			close()
			if len(state.saved) != 0 || state.remaining != 0 {
				t.Fatal("cleanup kept a retained probability buffer")
			}
		})
	}
}
