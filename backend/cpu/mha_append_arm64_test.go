//go:build goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAppendOnlyGroupedKeys(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	attend := ctx.NewAppendOnlyAttention(tensor.F32)
	if attend == nil || ctx.NewAppendOnlyAttention(tensor.F64) != nil {
		t.Fatal("unexpected prepared attention support")
	}
	const width, rows = 2048, 2580
	k := tensor.New(tensor.F32, tensor.Shape{rows, width})
	v := tensor.New(tensor.F32, k.Shape())
	q := tensor.New(tensor.F32, tensor.Shape{1, 2 * width})
	for n, x := range []*tensor.Tensor{q, k, v} {
		state := uint32(n + 1)
		for i := range x.Storage().F32() {
			state = 1664525*state + 1013904223
			x.Storage().F32()[i] = float32(state>>8)/(1<<23) - 1
		}
	}
	var first *tensor.Tensor
	var snapshot []float32
	check := func(n, heads, window int) {
		t.Helper()
		keys, err := k.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		vals, err := v.Slice(0, 0, n)
		if err != nil {
			t.Fatal(err)
		}
		attrs := backend.AttnAttrs{Heads: heads, KVHeads: heads / 2, Causal: true, Window: window, ALiBi: true}
		expect, err := backend.Execute(ctx, backend.OpMHA, []*tensor.Tensor{q, keys, vals}, attrs)
		if err != nil {
			t.Fatal(err)
		}
		got, err := attend(q, keys, vals, attrs)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range expect[0].Storage().F32() {
			if math.Float32bits(x) != math.Float32bits(got.Storage().F32()[i]) {
				t.Fatalf("rows %d heads %d window %d: different output at %d", n, heads, window, i)
			}
		}
		if first == nil {
			first = got
			snapshot = append([]float32(nil), got.Storage().F32()...)
		}
	}
	check(2048, 16, 0)
	check(2049, 16, 0)
	check(rows, 16, 0) // Grow beyond the initial reserve.
	check(rows, 32, 0) // Same row width, different head geometry.
	check(8, 16, 3)    // Truncate through an ordinary sliding-window call.
	for i := range k.Storage().F32()[8*width:] {
		k.Storage().F32()[8*width+i] *= -1
	}
	check(2051, 16, 0)
	check(2052, 16, 127)
	k.Storage().F32()[2052*width] = math.Float32frombits(0x7fc01234)
	check(2053, 16, 0) // Exceptional scores replay the ordinary kernel.
	for i, x := range snapshot {
		if math.Float32bits(x) != math.Float32bits(first.Storage().F32()[i]) {
			t.Fatal("a later call changed an earlier output")
		}
	}
}
