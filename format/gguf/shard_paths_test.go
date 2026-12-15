package gguf

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func writeShardFile(t *testing.T, path string, meta map[string]any, tensors map[string]float32) {
	t.Helper()
	f := &File{Metadata: meta, Tensors: map[string]*tensor.Tensor{}}
	for name, v := range tensors {
		f.Tensors[name] = tensor.FromFloat32(tensor.Shape{2}, []float32{v, 3})
	}
	if err := WriteFile(path, f); err != nil {
		t.Fatal(err)
	}
}

func splitMeta(index, count uint16, total int32) map[string]any {
	return map[string]any{"split.no": index, "split.count": count, "split.tensors.count": total}
}

func tensorValue(t *testing.T, h *RawFileHandle, name string) float32 {
	t.Helper()
	got, err := h.Tensors[name].Dequantize()
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return got.Storage().F32()[0]
}

// llama.cpp's --shard: numbered shards may live elsewhere, other GGUFs add
// tensors, and an external per-layer embedding table replaces the model's.
func TestOpenRawModelShards(t *testing.T) {
	dir, other := t.TempDir(), t.TempDir()
	first := filepath.Join(dir, "m-00001-of-00003.gguf")
	writeShardFile(t, first, splitMeta(0, 3, 3), map[string]float32{"embd": 1})
	moved := filepath.Join(other, "m-00002-of-00003.gguf")
	writeShardFile(t, moved, splitMeta(1, 3, 3), map[string]float32{"blk": 2})
	writeShardFile(t, filepath.Join(dir, "m-00003-of-00003.gguf"), splitMeta(2, 3, 3), map[string]float32{pleTensor: 3})

	if _, err := OpenRawModel(first); err == nil {
		t.Fatal("opened without the moved shard")
	}
	h, err := OpenRawModelShards(first, []string{moved, first})
	if err != nil {
		t.Fatal(err)
	}
	if len(h.Tensors) != 3 || tensorValue(t, h, "blk") != 2 || tensorValue(t, h, pleTensor) != 3 {
		t.Fatalf("moved shard: %d tensors", len(h.Tensors))
	}
	h.Close()

	// An extra GGUF adds tensors; one that repeats a model tensor is refused.
	extra := filepath.Join(other, "extra.gguf")
	writeShardFile(t, extra, map[string]any{}, map[string]float32{"adapter": 7})
	h, err = OpenRawModelShards(first, []string{moved, extra})
	if err != nil || tensorValue(t, h, "adapter") != 7 || len(h.Tensors) != 4 {
		t.Fatalf("extra: %v", err)
	}
	h.Close()
	dup := filepath.Join(other, "dup.gguf")
	writeShardFile(t, dup, map[string]any{}, map[string]float32{"blk": 9})
	if _, err := OpenRawModelShards(first, []string{moved, dup}); err == nil || !strings.Contains(err.Error(), "duplicate tensor") {
		t.Fatalf("duplicate: %v", err)
	}

	// An external per-layer table replaces the model's, and its numbered
	// shard may then be missing.
	ple := filepath.Join(other, "ple.gguf")
	writeShardFile(t, ple, map[string]any{}, map[string]float32{pleTensor: 8})
	h, err = OpenRawModelShards(first, []string{moved, ple})
	if err != nil || tensorValue(t, h, pleTensor) != 8 || len(h.Tensors) != 3 {
		t.Fatalf("override: %v", err)
	}
	h.Close()
	if err := os.Remove(filepath.Join(dir, "m-00003-of-00003.gguf")); err != nil {
		t.Fatal(err)
	}
	h, err = OpenRawModelShards(first, []string{moved, ple})
	if err != nil || tensorValue(t, h, pleTensor) != 8 {
		t.Fatalf("missing PLE shard: %v", err)
	}
	h.Close()
	if _, err := OpenRawModelShards(first, []string{moved}); err == nil {
		t.Fatal("opened with a missing shard and no external table")
	}
}

// A first shard without the numbered name takes the rest in the given order.
func TestOpenRawModelShardsUnnumberedNames(t *testing.T) {
	dir := t.TempDir()
	a, b := filepath.Join(dir, "a.gguf"), filepath.Join(dir, "b.gguf")
	writeShardFile(t, a, splitMeta(0, 2, 2), map[string]float32{"x": 1})
	writeShardFile(t, b, splitMeta(1, 2, 2), map[string]float32{"y": 2})
	if _, err := OpenRawModel(a); err == nil {
		t.Fatal("opened an unnumbered first shard alone")
	}
	h, err := OpenRawModelShards(a, []string{b})
	if err != nil || tensorValue(t, h, "y") != 2 {
		t.Fatalf("ordered shards: %v", err)
	}
	h.Close()
	if _, err := OpenRawModelShards(b, []string{a}); err == nil {
		t.Fatal("opened from the second shard")
	}
}

func TestExtraShardCannotMaskIncompleteSplit(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "m-00001-of-00002.gguf")
	second := filepath.Join(dir, "m-00002-of-00002.gguf")
	extra := filepath.Join(dir, "extra.gguf")
	writeShardFile(t, first, splitMeta(0, 2, 3), map[string]float32{"embd": 1, pleTensor: 2})
	writeShardFile(t, extra, map[string]any{}, map[string]float32{pleTensor: 3})
	if h, err := OpenRawModelShards(first, []string{extra}); err == nil {
		h.Close()
		t.Error("replacement table masked a missing non-table shard")
	}
	writeShardFile(t, first, splitMeta(0, 2, 3), map[string]float32{"embd": 1})
	writeShardFile(t, second, splitMeta(1, 2, 3), map[string]float32{"blk": 2})
	writeShardFile(t, extra, map[string]any{}, map[string]float32{"unrelated": 3})
	if h, err := OpenRawModelShards(first, []string{extra}); err == nil {
		h.Close()
		t.Error("unrelated extra tensor masked an incomplete split")
	}
}
