package hostmoe

import (
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestPrefillCombinesAcrossBufferLimit(t *testing.T) {
	const tokens, dim = 1024, 1024
	x := tensor.New(tensor.F32, tensor.Shape{tokens, dim})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = 1
	}
	// The first four expert outputs fill the buffer budget. Starting a new
	// band must preserve the previous sum and the original addition order.
	weights := []float64{1e20, 1, -1e20, 3, 0.5}
	routes := make([][]Route, len(weights))
	for e, weight := range weights {
		for t := range tokens {
			routes[e] = append(routes[e], Route{Row: t, Weight: weight})
		}
	}
	got, err := run(x, routes, func(_ int, batch *tensor.Tensor) (*tensor.Tensor, error) {
		return batch, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got.Storage().F32() {
		if v != 3.5 {
			t.Fatalf("output[%d]=%v, want 3.5", i, v)
		}
	}
}
