package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// writeMLXTokenizer adds a 64-token Qwen3.5-style tokenizer to an MLX
// fixture folder: 60 byte-level pieces and four added tokens, one of which
// is not flagged special but looks special.
func writeMLXTokenizer(t *testing.T, dir string, tokenizerConfig map[string]any) []byte {
	t.Helper()
	vocab := map[string]int{}
	for _, piece := range strings.Split("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456Ġ", "") {
		vocab[piece] = len(vocab)
	}
	added := []map[string]any{
		{"id": 60, "content": "<|endoftext|>", "special": true},
		{"id": 61, "content": "<|im_start|>", "special": true},
		{"id": 62, "content": "<|im_end|>", "special": true},
		{"id": 63, "content": "<|fim_prefix|>", "special": false},
	}
	pattern := `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	tokenizer, err := json.Marshal(map[string]any{
		"model":        map[string]any{"type": "BPE", "ignore_merges": false, "vocab": vocab, "merges": []string{}},
		"added_tokens": added,
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": pattern}, "behavior": "Isolated", "invert": false},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	config, err := json.Marshal(tokenizerConfig)
	if err != nil {
		t.Fatal(err)
	}
	template := "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}" +
		"{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	for name, data := range map[string][]byte{
		"tokenizer.json": tokenizer, "tokenizer_config.json": config, "chat_template.jinja": []byte(template),
	} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return tokenizer
}

// An MLX folder opens as the GGUF file llama.cpp would write for it: same
// model, same tokenizer, end-of-turn token and chat template from the
// tokenizer files, and a calibration fingerprint that follows the files.
func TestOpenMLXCheckpoint(t *testing.T) {
	_, _, dir := testutil.WriteQwen35MLX(t)
	tokenizerJSON := writeMLXTokenizer(t, dir, map[string]any{"eos_token": "<|im_end|>", "pad_token": map[string]any{"content": "<|endoftext|>"}, "bos_token": nil})
	if !isMLXCheckpoint(dir) || isMLXCheckpoint(filepath.Join(dir, "config.json")) || isMLXCheckpoint(t.TempDir()) {
		t.Fatal("isMLXCheckpoint misclassified a path")
	}
	named := filepath.Join(t.TempDir(), "Qwen3.5-9B-4bit")
	if err := os.Rename(dir, named); err != nil {
		t.Fatal(err)
	}
	dir = named
	for _, path := range []string{dir, dir + "/"} {
		if got := servedModelName(path); got != "Qwen3.5-9B-4bit" {
			t.Fatalf("model name of %s is %q, want Qwen3.5-9B-4bit", path, got)
		}
	}
	if got := servedModelName("/models/Qwen3.5-9B-Q4_K_M.gguf"); got != "Qwen3.5-9B-Q4_K_M" {
		t.Fatalf("GGUF model name %q", got)
	}
	raw, err := openMLXCheckpoint(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	meta := raw.Metadata
	if meta["tokenizer.ggml.eos_token_id"] != uint32(62) || meta["tokenizer.ggml.padding_token_id"] != uint32(60) {
		t.Fatalf("eos %v, padding %v; want 62 and 60", meta["tokenizer.ggml.eos_token_id"], meta["tokenizer.ggml.padding_token_id"])
	}
	if _, ok := meta["tokenizer.ggml.bos_token_id"]; ok {
		t.Fatal("a null bos_token produced a BOS id")
	}
	types := meta["tokenizer.ggml.token_type"].([]any)
	if types[0] != int32(1) || types[62] != int32(3) || types[63] != int32(3) {
		t.Fatalf("token types %v %v %v, want 1 3 3", types[0], types[62], types[63])
	}

	cfg, _, err := modelConfig(raw, "")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Template == nil || !slices.Contains(cfg.EOS, 62) || cfg.BOS != nil {
		t.Fatalf("template %v, EOS %v, BOS %v", cfg.Template != nil, cfg.EOS, cfg.BOS)
	}
	reference, err := nlp.BPEFromJSON(tokenizerJSON)
	if err != nil {
		t.Fatal(err)
	}
	text := "Hello world 42"
	if got, want := cfg.Tokenizer.Encode(text), reference.Encode(text); !slices.Equal(got, want) {
		t.Fatalf("%q encoded as %v, want %v", text, got, want)
	}

	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	want, err := nlp.QuantQwen35FromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	got, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	ctxWant, ctxGot := nlp.NewQuantProjectionContext(want.Out), nlp.NewQuantProjectionContext(got.Out)
	stWant, stGot := want.NewDecodeState(), got.NewDecodeState()
	for _, token := range []int{3, 17, 42} {
		a, err := want.DecodeStep(ctxWant, stWant, token)
		if err != nil {
			t.Fatal(err)
		}
		b, err := got.DecodeStep(ctxGot, stGot, token)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, b) {
			t.Fatalf("token %d: logits differ", token)
		}
	}

	first, err := calibrationFingerprint(raw, dir, false)
	if err != nil || !strings.HasPrefix(first, "mlx:") {
		t.Fatalf("fingerprint %q, %v", first, err)
	}
	// Same name and size, one byte changed.
	path := filepath.Join(dir, "chat_template.jinja")
	template, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	template[0] ^= 1
	if err := os.WriteFile(path, template, 0o644); err != nil {
		t.Fatal(err)
	}
	if second, err := calibrationFingerprint(raw, dir, false); err != nil || second == first {
		t.Fatalf("fingerprint did not follow a changed file: %q, %v", second, err)
	}
}

func TestOpenMLXCheckpointRejectsUnknownSpecialToken(t *testing.T) {
	_, _, dir := testutil.WriteQwen35MLX(t)
	writeMLXTokenizer(t, dir, map[string]any{"eos_token": "<|missing|>"})
	if _, err := openMLXCheckpoint(dir); err == nil || !strings.Contains(err.Error(), "<|missing|>") {
		t.Fatalf("err = %v, want a missing special token error", err)
	}
}

// Metal has no MLX4 expert kernels, so a routed MLX folder runs its experts
// on the CPU without --cpu-moe; a dense one keeps everything on Metal.
func TestMLX4ExpertsRunOnCPU(t *testing.T) {
	for _, c := range []struct {
		name   string
		write  func(testing.TB) (map[string]any, map[string]gguf.QuantTensor, string)
		routed bool
	}{{"dense", testutil.WriteQwen35MLX, false}, {"routed", testutil.WriteQwen35MoEMLX, true}} {
		_, _, dir := c.write(t)
		writeMLXTokenizer(t, dir, map[string]any{"eos_token": "<|im_end|>"})
		raw, err := openMLXCheckpoint(dir)
		if err != nil {
			t.Fatal(err)
		}
		if mlx4Experts(raw) != c.routed {
			t.Fatalf("%s: mlx4Experts = %t", c.name, !c.routed)
		}
		var log bytes.Buffer
		cfg := settings{log: &serverLog{out: &log, config: logSettings{verbose: true}}}
		if err := cfg.loadBatchOptions(raw); err != nil {
			t.Fatal(err)
		}
		if got := len(cfg.cpuExpertLayers) == 4; got != c.routed || strings.Contains(log.String(), "MLX 4-bit") != c.routed {
			t.Fatalf("%s: CPU expert layers %v, log %q", c.name, cfg.cpuExpertLayers, log.String())
		}
		raw.Close()
	}
}
