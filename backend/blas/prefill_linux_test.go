//go:build blas && cgo && linux && !goexperiment.simd

package blas

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestPromptUsesOrdinaryAttention(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	native, _ := backend.Get(backend.BLAS)
	q := tensor.Randn(tensor.F32, 1, tensor.Shape{129, 256})
	k := tensor.Randn(tensor.F32, 2, tensor.Shape{257, 64})
	v := tensor.Randn(tensor.F32, 3, k.Shape())
	in := []*tensor.Tensor{q, k, v}
	at := backend.AttnAttrs{Heads: 8, KVHeads: 2, Causal: true}
	run := func(b backend.Backend) []float32 {
		t.Helper()
		out, err := backend.Execute(backend.NewContext().WithBackend(b), backend.OpMHA, in, at)
		if err != nil {
			t.Fatal(err)
		}
		return out[0].Storage().F32()
	}
	want, got := run(cpu), run(native)
	if len(want) != len(got) {
		t.Fatalf("output size %d, want %d", len(got), len(want))
	}
	for i, y := range got {
		if math.Float32bits(y) != math.Float32bits(want[i]) {
			t.Fatalf("output at %d: %g, want %g", i, y, want[i])
		}
	}
}
