//go:build darwin && cgo

package metal_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestGatedDeltaNetMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const seq, dim = 15, 128
	input := func(width, seed int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{seq, width})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Sin(float64(i*seed + 1)))
		}
		return x
	}
	q, k, v, a, b := input(dim, 3), input(dim, 5), input(dim, 7), input(1, 11), input(1, 13)
	for _, gate := range []*tensor.Tensor{a, b} {
		for i, g := range gate.Storage().F32() {
			gate.Storage().F32()[i] = (1 + g) / 2
		}
	}
	ref, _ := backend.Get(backend.Ref)
	want, err := nn.GatedDeltaNet(backend.NewContext().WithBackend(ref), q, k, v, a, b)
	if err != nil {
		t.Fatal(err)
	}
	got, err := nn.GatedDeltaNet(backend.NewContext().WithBackend(metal.Backend{}), q, k, v, a, b)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range want.Storage().F32() {
		if y := got.Storage().F32()[i]; !(math.Abs(float64(y-w)) < 2e-5) {
			t.Fatalf("output %d: got %g want %g", i, y, w)
		}
	}
}
