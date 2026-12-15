package nlp_test

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func TestLoRAMergeLeavesWeightsIntactOnError(t *testing.T) {
	factor := tensor.FromFloat32(tensor.Shape{1, 1}, []float32{1})
	pair := nlp.LoRAPair{A: factor, B: factor}
	adapter := &nlp.LoRAAdapter{
		Pairs: map[string]nlp.LoRAPair{"first": pair, "second": pair},
	}
	weight := tensor.FromFloat32(tensor.Shape{1, 1}, []float32{2})
	weights := map[string]*tensor.Tensor{"first": weight}

	if err := adapter.Merge(weights, 1); err == nil {
		t.Fatal("merge succeeded with a missing base tensor")
	}
	if weights["first"] != weight || weight.Storage().F32()[0] != 2 {
		t.Fatal("merge changed the first weight before reporting the missing tensor")
	}
	weights["second"] = weight
	if err := adapter.Merge(weights, 1); err != nil {
		t.Fatal(err)
	}
	for name, got := range weights {
		if got.Storage().F32()[0] != 3 {
			t.Errorf("%s = %g after retry, want 3", name, got.Storage().F32()[0])
		}
	}
}
