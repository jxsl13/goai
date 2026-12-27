package nlp_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// TestQuantQwen35FromMLXMatchesGGUF loads the same weights twice, once from
// GGUF-named tensors and once from an MLX checkpoint in grouped head order,
// and requires the same logits.
func TestQuantQwen35FromMLXMatchesGGUF(t *testing.T) {
	meta, ref, dir := testutil.WriteQwen35MLX(t)
	want, err := nlp.QuantQwen35FromGGUF(meta, ref)
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := ck.Tensors["language_model.model.layers.0.mlp.gate_proj.weight"].GGType; got != uint32(gguf.MLX4) {
		t.Fatalf("gate projection read as type %d, want MLX4", got)
	}
	got, err := nlp.QuantQwen35FromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	if got.Config.Vocab != want.Config.Vocab || got.Config.RopeDim != want.Config.RopeDim || got.Config.ValueHeads != 6 {
		t.Fatalf("config %+v, want %+v", got.Config, want.Config)
	}
	ctx := nlp.NewQuantProjectionContext(want.Out)
	ws, gs := want.NewDecodeState(), got.NewDecodeState()
	for pos, token := range []int{3, 17, 42, 5, 63, 0, 29, 11} {
		w, err := want.DecodeStep(ctx, ws, token)
		if err != nil {
			t.Fatal(err)
		}
		g, err := got.DecodeStep(ctx, gs, token)
		if err != nil {
			t.Fatal(err)
		}
		for i := range w {
			if !(math.Abs(float64(g[i]-w[i])) <= 1e-4*max(1, math.Abs(float64(w[i])))) {
				t.Fatalf("pos %d logit %d: MLX %g, GGUF %g", pos, i, g[i], w[i])
			}
		}
	}
}

// TestQuantQwen35MoEFromMLXMatchesGGUF does the same for a routed model:
// switch_mlp stacks become the expert banks, the 8-bit router and shared
// expert gate arrive as F32, and the shared gate loses its unit dimension.
func TestQuantQwen35MoEFromMLXMatchesGGUF(t *testing.T) {
	meta, ref, dir := testutil.WriteQwen35MoEMLX(t)
	want, err := nlp.QuantQwen35FromGGUF(meta, ref)
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	gotMeta, tensors, err := nlp.Qwen35GGUFFromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"general.architecture", "qwen35moe.expert_count", "qwen35moe.expert_used_count",
		"qwen35moe.expert_feed_forward_length", "qwen35moe.expert_shared_feed_forward_length", "qwen35moe.embedding_length"} {
		if fmt.Sprint(gotMeta[key]) != fmt.Sprint(meta[key]) {
			t.Errorf("%s = %v, want %v", key, gotMeta[key], meta[key])
		}
	}
	for name, w := range ref {
		g, ok := tensors[name]
		if !ok || !slices.Equal(g.Shape, w.Shape) || g.GGType != w.GGType {
			t.Fatalf("%s: got %v type %d (present %t), want %v type %d", name, g.Shape, g.GGType, ok, w.Shape, w.GGType)
		}
	}
	if len(tensors) != len(ref) {
		t.Fatalf("%d tensors, want %d", len(tensors), len(ref))
	}
	tc := map[string]any{}
	for k, v := range ck.Config["text_config"].(map[string]any) {
		tc[k] = v
	}
	tc["num_experts_per_tok"] = 17.0
	if _, _, err := nlp.Qwen35GGUFFromMLX(&mlx.Checkpoint{Config: map[string]any{"text_config": tc}, Tensors: ck.Tensors}); err == nil || !strings.Contains(err.Error(), "num_experts_per_tok") {
		t.Errorf("17 of 16 experts per token: %v", err)
	}
	got, err := nlp.QuantQwen35FromGGUF(gotMeta, tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer got.Close()
	ctx := nlp.NewQuantProjectionContext(want.Out)
	ws, gs := want.NewDecodeState(), got.NewDecodeState()
	for pos, token := range []int{3, 17, 42, 5, 63, 0, 29, 11} {
		w, err := want.DecodeStep(ctx, ws, token)
		if err != nil {
			t.Fatal(err)
		}
		g, err := got.DecodeStep(ctx, gs, token)
		if err != nil {
			t.Fatal(err)
		}
		for i := range w {
			if !(math.Abs(float64(g[i]-w[i])) <= 1e-4*max(1, math.Abs(float64(w[i])))) {
				t.Fatalf("pos %d logit %d: MLX %g, GGUF %g", pos, i, g[i], w[i])
			}
		}
	}
}

func TestQuantQwen35FromMLXRejects(t *testing.T) {
	_, _, dir := testutil.WriteQwen35MLX(t)
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for name, edit := range map[string]func(map[string]any){
		"model type":             func(c map[string]any) { c["model_type"] = "llama" },
		"experts":                func(c map[string]any) { c["num_experts"] = 8.0 },
		"routed without experts": func(c map[string]any) { c["model_type"] = "qwen3_5_moe_text" },
		"head ratio":             func(c map[string]any) { c["linear_num_value_heads"] = 5.0 },
		"head width":             func(c map[string]any) { c["linear_value_head_dim"] = 64.0 },
	} {
		cfg := map[string]any{}
		for k, v := range ck.Config["text_config"].(map[string]any) {
			cfg[k] = v
		}
		edit(cfg)
		if _, err := nlp.QuantQwen35FromMLX(&mlx.Checkpoint{Config: map[string]any{"text_config": cfg}, Tensors: ck.Tensors}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	missing := map[string]gguf.QuantTensor{}
	for k, v := range ck.Tensors {
		if k != "language_model.model.layers.1.linear_attn.A_log" {
			missing[k] = v
		}
	}
	if _, err := nlp.QuantQwen35FromMLX(&mlx.Checkpoint{Config: ck.Config, Tensors: missing}); err == nil || !strings.Contains(err.Error(), "A_log") {
		t.Errorf("missing A_log: %v", err)
	}
}
