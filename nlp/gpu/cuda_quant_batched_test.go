//go:build cuda && cgo && (linux || windows)

package gpu_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend/cuda"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestBatchedCUDAMixedGGUF(t *testing.T) {
	if !cuda.Available() {
		if os.Getenv("GOAI_CUDA_REQUIRED") == "1" {
			t.Fatal("CUDA test lane has no usable device")
		}
		t.Skip("no CUDA device")
	}
	for _, spec := range []struct {
		name  string
		heads int
	}{{"head64", 4}, {"head128", 2}} {
		t.Run(spec.name, func(t *testing.T) {
			cfg := nlp.LlamaConfig{Vocab: 64, Ctx: 32, Dim: 256, Heads: spec.heads, KVHeads: 1,
				Layers: 2, Hidden: 256, Eps: 1e-5, RopeBase: 10000}
			m, err := nlp.NewLlama(cfg, 7)
			if err != nil {
				t.Fatal(err)
			}
			meta, tensors := nlp.LlamaToGGUF(m)
			formats := make(map[string]gguf.QuantType)
			for name, tensor := range tensors {
				if tensor.Ndim() == 2 {
					formats[name] = gguf.Q4_K
				}
			}
			formats["blk.0.attn_v.weight"] = gguf.Q6_K
			formats["blk.1.ffn_down.weight"] = gguf.Q8_0
			path := filepath.Join(t.TempDir(), "mixed.gguf")
			f, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			err = gguf.WriteQuantized(f, &gguf.File{Metadata: meta, Tensors: tensors}, formats)
			if closeErr := f.Close(); err == nil {
				err = closeErr
			}
			if err != nil {
				t.Fatal(err)
			}
			for _, cache := range []struct {
				name string
				opts []gpu.CUDABatchOption
			}{{"F32", nil}, {"I8", []gpu.CUDABatchOption{gpu.WithCUDAInt8KV()}}} {
				t.Run(cache.name, func(t *testing.T) {
					checkCUDABatchGreedy(t, path, cfg.Ctx, []int32{7, 23, 45}, cache.opts...)
				})
			}
		})
	}
}

func TestBatchedCUDALlama32Greedy(t *testing.T) {
	path := os.Getenv("GOAI_CUDA_LLAMA32_3B_GGUF")
	if path == "" {
		t.Skip("set GOAI_CUDA_LLAMA32_3B_GGUF to a Llama 3.2 3B Q4_K_M checkpoint")
	}
	if !cuda.Available() {
		t.Fatal("configured checkpoint test requires CUDA")
	}
	const context, steps = 128, 18
	prompt := []int{128000, 2028, 374, 264, 1296}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ref, err := gpu.NewCUDAFromGGUF(raw, context)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Generate(prompt, steps-len(prompt)+1, nlp.Greedy())
	ref.Release()
	if err != nil {
		t.Fatal(err)
	}
	input := make([]int32, len(prompt))
	for i, tok := range prompt {
		input[i] = int32(tok)
	}
	got := checkCUDABatchGreedy(t, path, context, input)
	if len(want) != steps+1 {
		t.Fatalf("single-stream decoder generated %d tokens, want %d", len(want)-len(prompt), steps-len(prompt)+1)
	}
	for pos := len(prompt) - 1; pos < steps; pos++ {
		if got[pos] != int32(want[pos+1]) {
			t.Fatalf("position %d: batched token %d, single-stream CUDA token %d", pos, got[pos], want[pos+1])
		}
	}
}

func TestBatchedCUDALlama8BMemoryBudget(t *testing.T) {
	path := os.Getenv("GOAI_CUDA_LLAMA_8B_GGUF")
	if path == "" {
		t.Skip("set GOAI_CUDA_LLAMA_8B_GGUF to a Llama 8B Q4_K_M checkpoint")
	}
	if !cuda.Available() {
		t.Fatal("configured checkpoint test requires CUDA")
	}
	_, total := cuda.MemInfo()
	if total == 0 || total > 12<<30 {
		t.Fatalf("the 12 GiB test requires a CUDA device with at most 12 GiB visible memory, got %d bytes", total)
	}
	checkCUDABatchGreedy(t, path, 1024, []int32{128000, 2028, 374, 264, 1296}, gpu.WithCUDAInt8KV())
}

func checkCUDABatchGreedy(t *testing.T, path string, context int, prompt []int32, opts ...gpu.CUDABatchOption) []int32 {
	t.Helper()
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const streams = 32
	dec, err := gpu.NewBatchedCUDAFromGGUF(raw, streams, context, opts...)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()

	single := dec.NewSequence()
	want := make([]int32, 18)
	var token int32
	for pos := range want {
		if pos < len(prompt) {
			token = prompt[pos]
		}
		next, err := dec.Decode([]gpudecode.BatchSequence{single}, []int32{token})
		if err != nil {
			t.Fatalf("single stream at position %d: %v", pos, err)
		}
		want[pos], token = next[0], next[0]
	}
	single.Release()

	active := make([]gpudecode.BatchSequence, streams)
	tokens := make([]int32, streams)
	for row := range active {
		active[row] = dec.NewSequence()
		defer active[row].Release()
	}
	for pos, expected := range want {
		if pos < len(prompt) {
			for row := range tokens {
				tokens[row] = prompt[pos]
			}
		}
		next, err := dec.Decode(active, tokens)
		if err != nil {
			t.Fatalf("batch at position %d: %v", pos, err)
		}
		for row, tok := range next {
			if tok != expected || active[row].Len() != pos+1 {
				t.Fatalf("row %d at position %d: token %d and length %d, want %d and %d",
					row, pos, tok, active[row].Len(), expected, pos+1)
			}
		}
		copy(tokens, next)
	}
	return want
}
