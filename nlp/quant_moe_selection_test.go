package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestQuantMoESelectionBiasKeepsUnbiasedWeights(t *testing.T) {
	for _, tc := range []struct {
		name    string
		sigmoid bool
		logits  []float64
		want    []float64
	}{
		{"sigmoid", true, []float64{-math.Log(4), 0, math.Log(4)}, []float64{0.25, 1}},
		{"softmax", false, []float64{math.Log(.2), math.Log(.3), math.Log(.5)}, []float64{.25 / .7, .625 / .7}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &QuantMoE{
				TopK: 2, selectionBias: []float32{0.8, 0, 0},
				sigmoidGate: tc.sigmoid, selectionWeightScale: 1.25,
			}
			ids, weights := m.route(tc.logits)
			if !slices.Equal(ids, []int{0, 2}) {
				t.Fatalf("selected %v, want [0 2]", ids)
			}
			for i, w := range weights {
				if math.Abs(w-tc.want[i]) > 1e-7 {
					t.Fatalf("weight %d = %g, want %g", i, w, tc.want[i])
				}
			}
		})
	}
}
