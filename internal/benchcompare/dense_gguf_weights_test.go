package benchcompare

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// TestDenseGGUFMatchesHF checks the conversion used for external llama.cpp
// benchmarks, including GGUF's Q/K permutation and the tied output head.
func TestDenseGGUFMatchesHF(t *testing.T) {
	dir, path := os.Getenv("GOAI_DENSE_MODEL"), os.Getenv("GOAI_DENSE_GGUF")
	if testing.Short() || dir == "" || path == "" {
		t.Skip("set GOAI_DENSE_MODEL and GOAI_DENSE_GGUF for a checkpoint comparison")
	}
	config, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := nlp.LlamaConfigFromHF(config)
	if err != nil {
		t.Fatal(err)
	}
	hf, _, err := safetensors.LoadFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.LlamaFromHF(hf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	meta, weights := nlp.LlamaToGGUF(model)
	file, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	for _, key := range []string{"general.architecture", "llama.embedding_length", "llama.feed_forward_length", "llama.block_count", "llama.attention.head_count", "llama.attention.head_count_kv", "llama.rope.freq_base", "llama.attention.layer_norm_rms_epsilon"} {
		if !reflect.DeepEqual(meta[key], file.Metadata[key]) {
			t.Fatalf("%s = %v (%T), want %v (%T)", key, file.Metadata[key], file.Metadata[key], meta[key], meta[key])
		}
	}
	if _, head := file.Tensors["output.weight"]; !head && hf["lm_head.weight"] == nil {
		delete(weights, "output.weight")
	}
	if len(weights) != len(file.Tensors) {
		t.Fatalf("GGUF has %d tensors, want %d", len(file.Tensors), len(weights))
	}
	var total int64
	for name, w := range weights {
		got, ok := file.Tensors[name]
		if !ok || got.GGType != 0 || !slices.Equal(got.Shape, w.Shape()) {
			t.Fatalf("%s differs in presence, type or shape", name)
		}
		f32 := w.Cast(tensor.F32).Contiguous()
		values := f32.Storage().F32()[:f32.Numel()]
		if len(got.Data) != 4*len(values) {
			t.Fatalf("%s has %d bytes for %d values", name, len(got.Data), len(values))
		}
		for i, v := range values {
			if binary.LittleEndian.Uint32(got.Data[4*i:]) != math.Float32bits(v) {
				t.Fatalf("%s differs at element %d", name, i)
			}
		}
		total += int64(len(values))
	}
	t.Logf("%d tensors, %d identical float32 values", len(weights), total)
}
