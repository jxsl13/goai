package cpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAppendOnlyAttentionIntoMatchesIndependentOutputs(t *testing.T) {
	b := &Backend{}
	ctx := backend.NewContext().WithBackend(b)
	into, ok := b.NewAppendOnlyAttentionInto(tensor.F32)
	if !ok {
		t.Fatal("expected FP32 destination support")
	}
	ordinary, ok := b.NewAppendOnlyAttention(tensor.F32)
	if !ok {
		t.Fatal("expected FP32 attention support")
	}
	const dm, kvDM, maxKeys = 512, 128, 257
	q := tensor.New(tensor.F32, tensor.Shape{1, dm})
	keys := tensor.New(tensor.F32, tensor.Shape{maxKeys, kvDM})
	values := tensor.New(tensor.F32, tensor.Shape{maxKeys, kvDM})
	dst := tensor.New(tensor.F32, q.Shape())
	for i := range q.Storage().F32() {
		q.Storage().F32()[i] = float32(math.Sin(float64(i)))
	}
	for i := range keys.Storage().F32() {
		keys.Storage().F32()[i] = float32(math.Cos(float64(i)))
		values.Storage().F32()[i] = float32(math.Sin(float64(i) * 0.125))
	}
	attrs := backend.AttnAttrs{Heads: 8, KVHeads: 2}
	var prior *tensor.Tensor
	var saved []float32
	for _, rows := range []int{1, 2, 127, 128, maxKeys} {
		k, err := keys.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		v, err := values.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		in := []*tensor.Tensor{q, k, v}
		if err := into(ctx, in, []*tensor.Tensor{q}, attrs); err == nil {
			t.Fatal("accepted a destination that aliases the query")
		}
		for i := range dst.Storage().F32() {
			dst.Storage().F32()[i] = float32(math.NaN())
		}
		if err := into(ctx, in, []*tensor.Tensor{dst}, attrs); err != nil {
			t.Fatal(err)
		}
		want, err := ordinary(ctx, in, attrs)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range dst.Storage().F32() {
			if math.Float32bits(value) != math.Float32bits(want[0].Storage().F32()[i]) {
				t.Fatalf("key rows %d, output %d differs", rows, i)
			}
		}
		if prior != nil && !slices.Equal(saved, prior.Storage().F32()) {
			t.Fatal("ordinary attention overwrote its previous output")
		}
		prior = want[0]
		saved = slices.Clone(prior.Storage().F32())
	}
}
