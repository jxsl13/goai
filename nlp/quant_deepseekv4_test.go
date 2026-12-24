package nlp

import (
	"bytes"
	"maps"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func readDeepSeekV4Fixture(t *testing.T, quantized bool) *gguf.RawFileHandle {
	t.Helper()
	var buf bytes.Buffer
	if err := testutil.EncodeDeepSeekV4GGUF(&buf, quantized); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.ReadRaw(&buf)
	if err != nil {
		t.Fatal(err)
	}
	return &gguf.RawFileHandle{RawFile: raw}
}

func loadDeepSeekV4Fixture(t *testing.T, quantized bool) *QuantDeepSeekV4 {
	t.Helper()
	m, err := QuantDeepSeekV4FromGGUF(readDeepSeekV4Fixture(t, quantized))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func deepSeekV4TestPrompt(n int) []int {
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = (i*i*7 + 3*i + 5) % 64
	}
	return prompt
}

// Greedy output of llama-server b13171 on the same unquantized file, and its
// log probabilities for the first new token. The prompt completes two blocks of
// 128 positions and 67 of 4 positions, of which a query may read eight.
// Reproduce with: --device none -fa off -ctk f32 -ctv f32.
var (
	deepSeekV4LlamaTokens   = []int{10, 42, 0, 25, 28, 42, 60, 11, 25, 28, 42, 60}
	deepSeekV4LlamaLogProbs = []float64{
		-7.5743, -8.4338, -3.3657, -4.0540, -9.3198, -7.5783, -3.3116, -5.4471,
		-10.4407, -7.2782, -1.7354, -4.4409, -9.4912, -5.1025, -3.5510, -8.3105,
		-9.0530, -3.6888, -3.6373, -8.4442, -6.9221, -3.5453, -5.0267, -9.6615,
		-8.1649, -2.3215, -6.1453, -8.4819, -4.4486, -3.1862, -9.1061, -9.1272,
		-4.6021, -3.7353, -8.6960, -6.2457, -3.5224, -5.3309, -9.7368, -5.4401,
		-3.1460, -7.8371, -9.1519, -3.8938, -3.8029, -8.4704, -8.3694, -3.5484,
		-5.7088, -9.9476, -5.3131, -2.5444, -6.5696, -9.0501, -3.5163, -3.2174,
		-8.7508, -10.1396, -3.9175, -3.6202, -8.6927, -6.4880, -3.1638, -7.0703,
	}
)

func TestQuantDeepSeekV4MatchesLlamaCpp(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, false)
	prompt := deepSeekV4TestPrompt(270)
	got, err := m.Generate(prompt, len(deepSeekV4LlamaTokens), Greedy())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got[len(prompt):], deepSeekV4LlamaTokens) {
		t.Errorf("generated %v, llama.cpp %v", got[len(prompt):], deepSeekV4LlamaTokens)
	}
	logits, err := m.decodeRows(NewQuantProjectionContext(m.Out), m.NewDecodeState(), prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v))
	}
	for id, want := range deepSeekV4LlamaLogProbs {
		if p := float64(logits[id]) - math.Log(sum); math.Abs(p-want) > 0.001 {
			t.Errorf("token %d: log probability %.4f, llama.cpp %.4f", id, p, want)
		}
	}
}

// The window and both kinds of blocks span chunk boundaries.
func TestQuantDeepSeekV4ChunksMatchSteps(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, false)
	prompt := deepSeekV4TestPrompt(140)
	ctx := NewQuantProjectionContext(m.Out)
	steps := m.NewDecodeState()
	var want []float32
	for _, token := range prompt {
		var err error
		if want, err = m.DecodeStep(ctx, steps, token); err != nil {
			t.Fatal(err)
		}
	}
	for _, size := range []int{3, 4, 7, 32, 140} {
		st := m.NewDecodeState()
		var got []float32
		for chunk := range slices.Chunk(prompt, size) {
			var err error
			// Rows without logits skip the end of the last layer.
			if got, err = m.decodeRows(ctx, st, chunk, st.Len()+len(chunk) == len(prompt)); err != nil {
				t.Fatal(err)
			}
		}
		if st.Len() != len(prompt) {
			t.Errorf("chunks of %d: state has %d tokens", size, st.Len())
		}
		for i := range got {
			if math.Abs(float64(got[i]-want[i])) > 1e-3 {
				t.Fatalf("chunks of %d: logit %d is %v, single steps give %v", size, i, got[i], want[i])
			}
		}
		// The next query reads 16 positions with its own.
		for l, blocks := range []int{0, 35, 1, 35, 0} {
			if window, n := st.CachedKeys(m, l); window != 15 || n != blocks {
				t.Errorf("chunks of %d: layer %d holds %d positions and %d blocks, want 15 and %d", size, l, window, n, blocks)
			}
		}
	}
}

// The formats of the released files change the logits a little, not the model.
func TestQuantDeepSeekV4Quantized(t *testing.T) {
	prompt := deepSeekV4TestPrompt(12)
	var logits [2][]float32
	for i, quantized := range []bool{false, true} {
		m := loadDeepSeekV4Fixture(t, quantized)
		var err error
		if logits[i], err = m.decodeRows(NewQuantProjectionContext(m.Out), m.NewDecodeState(), prompt, true); err != nil {
			t.Fatal(err)
		}
	}
	var dot, a, b float64
	for i, v := range logits[0] {
		w := logits[1][i]
		dot, a, b = dot+float64(v*w), a+float64(v*v), b+float64(w*w)
	}
	if cos := dot / math.Sqrt(a*b); cos < 0.98 {
		t.Errorf("logits have a cosine similarity of %.4f to the unquantized ones", cos)
	}
}

func TestQuantDeepSeekV4RejectsTokens(t *testing.T) {
	m := loadDeepSeekV4Fixture(t, true)
	ctx := NewQuantProjectionContext(m.Out)
	for _, token := range []int{-1, m.Config.Vocab} {
		if _, err := m.DecodeStep(ctx, m.NewDecodeState(), token); err == nil {
			t.Errorf("token %d: no error", token)
		}
	}
	if _, err := m.DecodeStep(ctx, &DeepSeekV4DecodeState{}, 1); err == nil {
		t.Error("state of another model: no error")
	}
	if _, err := m.Generate(nil, 1, Greedy()); err == nil {
		t.Error("empty prompt: no error")
	}
}

func TestQuantDeepSeekV4RejectsMetadata(t *testing.T) {
	raw := readDeepSeekV4Fixture(t, true)
	valid := raw.Metadata
	for _, tc := range []struct {
		key   string
		value any
		want  string
	}{
		{"general.architecture", "deepseek2", "want deepseek4"},
		{"deepseek4.attention.sliding_window", uint32(0), "sliding_window"},
		{"deepseek4.attention.q_lora_rank", nil, "q_lora_rank"},
		{"deepseek4.attention.compress_ratios", []any{uint32(0), uint32(4)}, "2 entries for 5 layers"},
		{"deepseek4.attention.compress_ratios", []any{uint32(0), uint32(8), uint32(0), uint32(0), uint32(0)}, "contains 8"},
		{"deepseek4.attention.compress_rope_freq_base", nil, "rotary bases"},
		{"deepseek4.attention.output_group_count", uint32(3), "3 output groups"},
		{"deepseek4.rope.dimension_count", uint32(256), "128 indexer channels"},
		{"deepseek4.rope.scaling.type", "linear", `scaling "linear"`},
		{"deepseek4.rope.scaling.factor", float32(0.5), "scaling factor"},
		{"deepseek4.hyper_connection.epsilon", nil, "hyper_connection.epsilon"},
		{"deepseek4.hash_layer_count", uint32(6), "6 hash-routed of 5"},
		{"deepseek4.expert_gating_func", uint32(2), "want 4"},
		{"deepseek4.expert_group_count", uint32(2), "2 expert groups"},
		{"deepseek4.expert_used_count", uint32(17), "17 of 16 experts"},
		{"deepseek4.swiglu_clamp_exp", []any{float32(1)}, "1 entries for 5 layers"},
		{"deepseek4.swiglu_clamp_shexp", "10", "want float32"},
	} {
		raw.Metadata = maps.Clone(valid)
		raw.Metadata[tc.key] = tc.value
		if tc.value == nil {
			delete(raw.Metadata, tc.key)
		}
		if _, err := QuantDeepSeekV4FromGGUF(raw); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s=%v: error %v, want %q", tc.key, tc.value, err, tc.want)
		}
	}
}

func TestQuantDeepSeekV4RejectsTensors(t *testing.T) {
	const routes = "blk.0.ffn_gate_tid2eid.weight"
	raw := readDeepSeekV4Fixture(t, true)
	valid := raw.Tensors
	bad := valid[routes]
	bad.Data = bytes.Clone(bad.Data)
	bad.Data[4*70] = 16 // the fixture has 16 experts
	floats := valid[routes]
	floats.GGType = uint32(gguf.F32)
	for _, tc := range []struct {
		name  string
		value gguf.QuantTensor
		want  string
	}{
		{routes, bad, "routes token 11 to expert 16 of 16"},
		{routes, floats, "want I32"},
		{"blk.1.attn_compressor_kv.weight", valid["blk.2.attn_compressor_kv.weight"], "blk.1.attn_compressor_kv.weight"},
		{"blk.3.ffn_up_exps.weight", gguf.QuantTensor{}, "missing blk.3.ffn_up_exps.weight"},
		{"blk.1.indexer.proj.weight", valid[routes], "blk.1.indexer.proj.weight"},
	} {
		raw.Tensors = maps.Clone(valid)
		raw.Tensors[tc.name] = tc.value
		if tc.value.Shape == nil {
			delete(raw.Tensors, tc.name)
		}
		if _, err := QuantDeepSeekV4FromGGUF(raw); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error %v, want %q", tc.name, err, tc.want)
		}
	}
}

// Blocks beyond the decoder that hold draft weights are not decoder blocks.
func TestQuantDeepSeekV4IgnoresDraftLayers(t *testing.T) {
	raw := readDeepSeekV4Fixture(t, true)
	raw.Metadata["deepseek4.nextn_predict_layers"] = uint32(1)
	for _, present := range []bool{false, true} {
		want := 5
		if present {
			want = 4
			raw.Tensors["blk.4.nextn.eh_proj.weight"] = gguf.QuantTensor{}
		}
		m, err := QuantDeepSeekV4FromGGUF(raw)
		if err != nil {
			t.Fatal(err)
		}
		if len(m.Layers) != want {
			t.Errorf("draft weights present %v: %d layers, want %d", present, len(m.Layers), want)
		}
	}
}

func TestQuantModelFromGGUFLoadsDeepSeekV4(t *testing.T) {
	if quantGGUFDecoders["deepseek4"] == nil {
		t.Fatal("deepseek4 has no quantized loader")
	}
}
