package nlp

import (
	"strings"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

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

// TestLinearRopeScaleRefusedWhereUnsupported checks the loaders that cannot
// apply a linear factor refuse it instead of dropping it: Phi-3 rotary
// profiles (any factor, also below 1) and the MoE loaders.
func TestLinearRopeScaleRefusedWhereUnsupported(t *testing.T) {
	for _, factor := range []float32{0.5, 2} {
		meta := map[string]any{phiRotaryGain: float32(1.19), "phi3.rope.scaling.factor": factor}
		if _, err := phi3Rotary(meta, 8, func(string) (*tensor.Tensor, error) { return nil, nil }); err == nil {
			t.Errorf("Phi-3 rotary profile with linear factor %g was accepted", factor)
		}
	}
	if r, err := phi3Rotary(map[string]any{phiRotaryGain: float32(1.19)}, 8, func(string) (*tensor.Tensor, error) { return nil, nil }); err != nil || r == nil {
		t.Fatalf("Phi-3 rotary profile without scaling: %v, %v", r, err)
	}
	meta := map[string]any{
		"general.architecture": "llama", "llama.embedding_length": uint32(8), "llama.block_count": uint32(1), "llama.feed_forward_length": uint32(16),
		"llama.attention.head_count": uint32(2), "llama.expert_count": uint32(2), "llama.rope.scaling.factor": float32(2),
	}
	if _, err := quantMoEModelFromGGUF("llama", meta, nil, false); err == nil || !strings.Contains(err.Error(), "linear rotary scaling") {
		t.Errorf("quantized MoE loader: %v, want a linear scaling refusal", err)
	}
	if _, err := MixtralFromGGUF(meta, nil); err == nil || !strings.Contains(err.Error(), "linear rotary scaling") {
		t.Errorf("Mixtral loader: %v, want a linear scaling refusal", err)
	}
	meta["llama.rope.scaling.type"] = "yarn"
	if _, err := quantMoEModelFromGGUF("llama", meta, nil, false); err == nil || !strings.Contains(err.Error(), "YaRN rotary scaling") {
		t.Errorf("quantized MoE loader: %v, want a YaRN refusal", err)
	}
	if _, err := MixtralFromGGUF(meta, nil); err == nil || !strings.Contains(err.Error(), "YaRN rotary scaling") {
		t.Errorf("Mixtral loader: %v, want a YaRN refusal", err)
	}
	yarn := map[string]any{phiRotaryGain: float32(1.19), "phi3.rope.scaling.type": "yarn"}
	if _, err := phi3Rotary(yarn, 8, func(string) (*tensor.Tensor, error) { return nil, nil }); err == nil || !strings.Contains(err.Error(), "YaRN") {
		t.Errorf("Phi-3 rotary profile with YaRN: %v, want a refusal", err)
	}
}
