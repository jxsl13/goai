package nlp_test

import (
	"math"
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

func TestQuantQwen35FromMLXRejects(t *testing.T) {
	_, _, dir := testutil.WriteQwen35MLX(t)
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for name, edit := range map[string]func(map[string]any){
		"model type": func(c map[string]any) { c["model_type"] = "llama" },
		"experts":    func(c map[string]any) { c["num_experts"] = 8.0 },
		"head ratio": func(c map[string]any) { c["linear_num_value_heads"] = 5.0 },
		"head width": func(c map[string]any) { c["linear_value_head_dim"] = 64.0 },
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
