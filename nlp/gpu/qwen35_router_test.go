package gpu

import (
	"math"
	"testing"
)

func TestPackRouter(t *testing.T) {
	weights := make([]float32, routerWidth*routerExperts)
	for i := range weights {
		code := i % routerGroup
		if code == routerGroup-1 {
			code = 255 - i/routerGroup%2
		}
		if i/routerGroup%2 == 1 {
			code = 255 - code
		}
		weights[i] = float32(code-71) * 0.0009765625
	}
	packed := packRouter(weights)
	if len(packed) != routerPackedSize {
		t.Fatalf("packed %d words", len(packed))
	}
	for i, w := range weights {
		g := packed[i/routerGroup*routerWords:]
		word := math.Float32bits(g[2+(i%routerGroup)/4])
		code := byte(word >> (8 * (i % 4)))
		if got := float32(code)*g[0] + g[1]; math.Float32bits(got) != math.Float32bits(w) {
			t.Fatalf("weight %d: got %g want %g", i, got, w)
		}
	}
	if packRouter(weights[1:]) != nil {
		t.Fatal("accepted short input")
	}
	for _, v := range []float32{0.0001, math.SmallestNonzeroFloat32, 1, float32(math.NaN()), float32(math.Inf(1))} {
		weights[0] = v
		if packRouter(weights) != nil {
			t.Errorf("accepted incompatible weight %g", v)
		}
	}
	clear(weights)
	if packRouter(weights) != nil {
		t.Fatal("accepted zero step")
	}
}
