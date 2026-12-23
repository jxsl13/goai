package checkpoint

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestListCached(t *testing.T) {
	cache := t.TempDir()
	for _, name := range []string{
		"hf/unsloth/Qwen3-4B-GGUF/rev1/Qwen3-4B-Q4_K_M.gguf",
		"hf/unsloth/Qwen3-4B-GGUF/rev2/Qwen3-4B-Q4_K_M.gguf", // same tag, newer revision
		"hf/unsloth/Qwen3-4B-GGUF/rev2/Qwen3-4B.q8_0.gguf",
		"hf/unsloth/Qwen3-4B-GGUF/rev2/mmproj-F16.gguf",
		"hf/unsloth/Qwen3-4B-GGUF/rev2/mtp-Qwen3-4B-Q4_0.gguf",
		"hf/unsloth/Qwen3-4B-GGUF/index.json",
		"hf/ggml-org/Big-GGUF/rev/Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf",
		"hf/ggml-org/Big-GGUF/rev/Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf",
		"hf/ggml-org/Big-GGUF/rev/Big-Q8_0-00002-of-00003.gguf", // only a later shard
		"hf/ggml-org/Notag-GGUF/rev/model.gguf",                 // no tag after - or .
		"hf/ggml-org/Notag-GGUF/rev/README.md",
		"url/0123/model-Q4_0.gguf", // direct URLs have no repository
	} {
		path := filepath.Join(cache, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := ListCached(cache)
	if err != nil {
		t.Fatal(err)
	}
	want := []CachedModel{
		{"ggml-org/Big-GGUF", "Q4_K_M"},
		{"unsloth/Qwen3-4B-GGUF", "Q4_K_M"},
		{"unsloth/Qwen3-4B-GGUF", "Q8_0"},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("ListCached = %v, want %v", got, want)
	}
	if got, err := ListCached(t.TempDir()); err != nil || len(got) != 0 {
		t.Fatalf("empty cache: %v, %v", got, err)
	}
}
