//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func TestLFM2MetalCausalChunksAndReset(t *testing.T) {
	testLiquidMetalCausalChunksAndReset(t, "lfm2")
}

func TestLFM2MoEMetalCausalChunksAndReset(t *testing.T) {
	testLiquidMetalCausalChunksAndReset(t, "lfm2moe")
}

func TestLFM3MetalCausalChunksAndReset(t *testing.T) {
	testLiquidMetalCausalChunksAndReset(t, "lfm3")
}

func testLiquidMetalCausalChunksAndReset(t *testing.T, arch string) {
	t.Helper()
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := metalLiquidFixture(t, arch)
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	cpu := model.(interface {
		Forward(*backend.Context, []int) (*tensor.Tensor, error)
	})
	dec, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	for _, tokens := range [][]int{{1, 21, 33, 47, 6, 9, 52, 48, 16, 5, 15, 11, 12, 35, 40, 35, 1}, {18, 30, 60, 12, 37, 5, 2}} {
		want, err := cpu.Forward(backend.NewContext().WithBackend(backend.Reference()), tokens)
		if err != nil {
			t.Fatal(err)
		}
		vocab := want.Shape()[1]
		pos := 0
		for _, span := range []int{1, 3, 2, 5, 9} {
			end := min(len(tokens), pos+span)
			if end == pos {
				break
			}
			got, err := dec.StepN(tokens[pos:end], pos)
			if err != nil {
				t.Fatal(err)
			}
			checkLiquidLogits(t, got, want.Storage().F32()[pos*vocab:end*vocab], pos)
			pos = end
		}
		got, err := dec.StepNLast(tokens, 0)
		if err != nil {
			t.Fatal(err)
		}
		checkLiquidLogits(t, got, want.Storage().F32()[(len(tokens)-1)*vocab:], len(tokens)-1)
	}
	// Cross the production prompt chunk size with both attention and
	// convolution histories already populated.
	long, err := NewMetalFromGGUF(raw, windowDecoderRows+16)
	if err != nil {
		t.Fatal(err)
	}
	defer long.Release()
	tokens := make([]int, windowDecoderRows+7)
	for i := range tokens {
		tokens[i] = (i*13 + 19) % 64
	}
	want, err := cpu.Forward(backend.NewContext().WithBackend(backend.Reference()), tokens)
	if err != nil {
		t.Fatal(err)
	}
	got, err := long.StepNLast(tokens, 0)
	if err != nil {
		t.Fatal(err)
	}
	checkLiquidLogits(t, got, want.Storage().F32()[(len(tokens)-1)*64:], len(tokens)-1)

}

func checkLiquidLogits(t *testing.T, got, want []float32, pos int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("position %d: Metal gave %d logits, want %d", pos, len(got), len(want))
	}
	for i, x := range want {
		if diff := math.Abs(float64(got[i])-float64(x)) / math.Max(1, math.Abs(float64(x))); math.IsNaN(diff) || diff > 0.008 {
			t.Fatalf("position %d logit %d: Metal=%g CPU=%g", pos, i, got[i], x)
		}
	}
}

func metalLiquidFixture(t *testing.T, arch string) *gguf.RawFileHandle {
	t.Helper()
	const dim, vocab, heads, hidden = 64, 64, 1, 96
	taps := 3
	kv := []any{uint32(0), uint32(1), uint32(0)}
	if arch == "lfm3" {
		taps = 7
		kv = []any{uint32(0), uint32(1), uint32(1), uint32(0)}
	}
	meta := map[string]any{
		"general.architecture": arch, arch + ".embedding_length": uint32(dim), arch + ".context_length": uint32(windowDecoderRows + 16),
		arch + ".attention.head_count": uint32(heads), arch + ".attention.head_count_kv": kv,
		arch + ".feed_forward_length": uint32(hidden), arch + ".shortconv.l_cache": uint32(taps), arch + ".block_count": uint32(len(kv)),
		arch + ".attention.layer_norm_rms_epsilon": float32(1e-5), arch + ".rope.freq_base": float32(1e6),
	}
	if arch == "lfm3" {
		meta["lfm3.attention.sliding_window"] = uint32(9)
		meta["lfm3.attention.sliding_window_pattern"] = []any{false, false, true, false}
		meta["lfm3.rope.freq_base_swa"] = float32(10000)
	}
	const experts = 4
	if arch == "lfm2moe" {
		meta["lfm2moe.expert_count"] = uint32(experts)
		meta["lfm2moe.expert_used_count"] = uint32(2)
		meta["lfm2moe.expert_feed_forward_length"] = uint32(hidden)
		meta["lfm2moe.leading_dense_block_count"] = uint32(1)
		meta["lfm2moe.expert_gating_func"] = uint32(2)
		meta["lfm2moe.expert_weights_scale"] = float32(1.25)
	}
	quant := make(map[string]gguf.QuantType)
	weights := make(map[string]*tensor.Tensor)
	add := func(name string, shape tensor.Shape, mean, scale float64) {
		w := tensor.New(tensor.F32, shape)
		phase := float64(len(weights) + 1)
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(mean + scale*math.Sin(float64(i)*1.13+phase))
		}
		weights[name] = w
	}
	add("token_embd.weight", tensor.Shape{vocab, dim}, 0, 0.12)
	if arch == "lfm3" {
		add("output_norm.weight", tensor.Shape{dim}, 1, 0.1)
		add("rope_freqs.weight", tensor.Shape{dim / 2}, 1.5, 0.3)
	} else {
		add("token_embd_norm.weight", tensor.Shape{dim}, 1, 0.1)
	}
	for i, kvHeads := range kv {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_norm.weight", tensor.Shape{dim}, 1, 0.1)
		add(p+"ffn_norm.weight", tensor.Shape{dim}, 1, 0.1)
		if arch == "lfm2moe" && i > 0 {
			add(p+"ffn_gate_inp.weight", tensor.Shape{experts, dim}, 0, 0.07)
			add(p+"exp_probs_b.bias", tensor.Shape{experts}, 0, 0.35)
			add(p+"ffn_gate_exps.weight", tensor.Shape{experts, hidden, dim}, 0, 0.08)
			add(p+"ffn_up_exps.weight", tensor.Shape{experts, hidden, dim}, 0, 0.08)
			add(p+"ffn_down_exps.weight", tensor.Shape{experts, dim, hidden}, 0, 0.08)
			for _, suffix := range []string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"} {
				quant[p+suffix] = gguf.Q8_0
			}
		} else {
			add(p+"ffn_gate.weight", tensor.Shape{hidden, dim}, 0, 0.08)
			add(p+"ffn_up.weight", tensor.Shape{hidden, dim}, 0, 0.08)
			add(p+"ffn_down.weight", tensor.Shape{dim, hidden}, 0, 0.08)
		}
		if arch == "lfm3" {
			add(p+"post_attention_norm.weight", tensor.Shape{dim}, 1, 0.15)
			add(p+"post_ffw_norm.weight", tensor.Shape{dim}, 1, 0.2)
		}
		if kvHeads == uint32(1) {
			for _, name := range []string{"attn_q", "attn_k", "attn_v", "attn_output"} {
				add(p+name+".weight", tensor.Shape{dim, dim}, 0, 0.07)
			}
			add(p+"attn_q_norm.weight", tensor.Shape{dim}, 1, 0.2)
			add(p+"attn_k_norm.weight", tensor.Shape{dim}, 1, 0.2)
			if arch == "lfm3" {
				add(p+"attn_gate.weight", tensor.Shape{heads, dim}, 0, 0.12)
			}
		} else {
			add(p+"shortconv.conv.weight", tensor.Shape{dim, taps}, 0, 0.3)
			add(p+"shortconv.in_proj.weight", tensor.Shape{3 * dim, dim}, 0, 0.07)
			add(p+"shortconv.out_proj.weight", tensor.Shape{dim, dim}, 0, 0.07)
		}
	}
	path := filepath.Join(t.TempDir(), "lfm2.gguf")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	err = gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: weights}, quant)
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	return raw
}
