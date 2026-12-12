//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAppendOnlyNEONMatchesOrdinary(t *testing.T) {
	workers := runtime.GOMAXPROCS(4)
	t.Cleanup(func() { runtime.GOMAXPROCS(workers) })
	t.Run("four heads width 64", func(t *testing.T) { checkAppendOnlyNEONMatchesOrdinary(t, 16, 128) })
	t.Run("four heads width 128", func(t *testing.T) { checkAppendOnlyNEONMatchesOrdinary(t, 16, 256) })
	t.Run("paired heads", func(t *testing.T) { checkAppendOnlyNEONMatchesOrdinary(t, 8, 128) })
	t.Run("odd replication", func(t *testing.T) { checkAppendOnlyNEONMatchesOrdinary(t, 6, 128) })
}

func checkAppendOnlyNEONMatchesOrdinary(t *testing.T, heads, width int) {
	t.Helper()
	ctx := backend.NewContext().WithBackend(std)
	attend := ctx.NewAppendOnlyAttention(tensor.F32)
	if attend == nil {
		t.Fatal("expected prepared FP32 attention")
	}

	const rows, kvHeads = 1053, 2
	rng := rand.New(rand.NewPCG(19, 51))
	input := func(rows, width int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, width})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = rng.Float32() - 0.5
		}
		return x
	}
	q, k, v := input(1, width*heads/kvHeads), input(rows, width), input(rows, width)
	check := func(n, window int) {
		t.Helper()
		keys, _ := k.Slice(0, 0, n)
		values, _ := v.Slice(0, 0, n)
		attrs := backend.AttnAttrs{Heads: heads, KVHeads: kvHeads, Causal: true, Window: window}
		want, err := backend.Execute(ctx, backend.OpMHA, []*tensor.Tensor{q, keys, values}, attrs)
		if err != nil {
			t.Fatal(err)
		}
		got, err := attend(q, keys, values, attrs)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range want[0].Storage().F32() {
			if math.Float32bits(got.Storage().F32()[i]) != math.Float32bits(value) {
				t.Fatalf("rows %d window %d: different output at %d", n, window, i)
			}
		}
	}
	check(128, 0)
	check(129, 27)
	check(513, 0)
	k.Storage().F32()[513*width] = math.Float32frombits(0x7fc01234)
	check(514, 0)
	check(515, 0)
	check(12, 0)
	k.Storage().F32()[513*width] = 0.25
	check(1024, 27)
	check(rows, 0)
	check(rows, 1024)
}
