package nlp

import "testing"

func TestGGUFLinearRopeScale(t *testing.T) {
	for _, tc := range []struct {
		meta map[string]any
		want float64
		bad  bool
	}{
		{map[string]any{}, 0, false},
		{map[string]any{"llama.rope.scaling.factor": float32(4)}, 4, false},
		{map[string]any{"llama.rope.scaling.type": "linear", "llama.rope.scaling.factor": float32(2)}, 2, false},
		{map[string]any{"llama.rope.scale_linear": float32(8)}, 8, false},
		{map[string]any{"llama.rope.scaling.type": "linear", "llama.rope.scaling.factor": float32(1)}, 0, false},
		{map[string]any{"llama.rope.scaling.type": "none", "llama.rope.scaling.factor": float32(4)}, 0, false},
		{map[string]any{"llama.rope.scaling.type": "yarn", "llama.rope.scaling.factor": float32(4)}, 0, false},
		{map[string]any{"llama.rope.scaling.factor": float32(-2)}, 0, true},
	} {
		got, err := ggufLinearRopeScale("llama", tc.meta)
		if (err != nil) != tc.bad || got != tc.want {
			t.Errorf("%v: scale %g, error %v; want %g, error %v", tc.meta, got, err, tc.want, tc.bad)
		}
	}
	cfg := LlamaConfig{RopeBase: 10000, RopeScale: 4}
	if a := cfg.RoPE(2, 3); a.PosScale != 4 {
		t.Fatalf("RoPE attrs PosScale %g, want 4", a.PosScale)
	}
}
