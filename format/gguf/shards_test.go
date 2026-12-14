package gguf

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestOpenRawModel(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "model-00001-of-00003.gguf")
	second := filepath.Join(dir, "model-00002-of-00003.gguf")
	third := filepath.Join(dir, "model-00003-of-00003.gguf")
	write := func(path string, index uint16, key string, total int32) {
		t.Helper()
		f := &File{Metadata: map[string]any{
			"split.no": index, "split.count": uint16(3), "split.tensors.count": total,
		}, Tensors: map[string]*tensor.Tensor{}}
		if key == "" {
			f.Metadata["general.architecture"] = "qwen4exp"
		} else {
			f.Tensors[key] = tensor.FromFloat32(tensor.Shape{2}, []float32{float32(index), 3})
		}
		if err := WriteFile(path, f); err != nil {
			t.Fatal(err)
		}
	}
	write(first, 0, "", 2)
	write(second, 1, "embedding", 2)
	if _, err := OpenRawModel(first); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing shard: %v", err)
	}
	write(third, 2, "output", 2)
	h, err := OpenRawModel(first)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	if h.Metadata["general.architecture"] != "qwen4exp" || len(h.Tensors) != 2 {
		t.Fatal("incomplete shard set")
	}
	for name, want := range map[string]float32{"embedding": 1, "output": 2} {
		got, err := h.Tensors[name].Dequantize()
		if err != nil || got.Storage().F32()[0] != want {
			t.Fatalf("%s: %v, %v", name, got, err)
		}
	}
	mapped := h.owner != nil && len(h.owner.mappings) == 3
	for _, tc := range []struct {
		name string
		mode LoadMode
	}{
		{"buffered", LoadBuffered},
		{"mmap", LoadMmap},
	} {
		t.Run(tc.name, func(t *testing.T) {
			file, err := OpenRawModel(first, tc.mode)
			if tc.mode == LoadMmap && !mapped {
				if err == nil {
					file.Close()
					t.Fatal("required mapping fell back to buffered IO")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			defer file.Close()
			wantMappings := 0
			if tc.mode == LoadMmap {
				wantMappings = 3
			}
			if file.owner == nil || len(file.owner.mappings) != wantMappings {
				t.Fatalf("expected %d shard mappings", wantMappings)
			}
			for name, tensor := range h.Tensors {
				if !bytes.Equal(file.Tensors[name].Data, tensor.Data) {
					t.Fatalf("load mode changed bytes of %q", name)
				}
			}
		})
	}
	alias := *h
	if err := alias.Close(); err != nil {
		t.Fatal(err)
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenRawModel(second); err == nil {
		t.Fatal("accepted a noninitial shard")
	}
	for _, tc := range []struct {
		index uint16
		key   string
		total int32
	}{{1, "other", 2}, {2, "embedding", 2}, {2, "other", 3}} {
		write(third, tc.index, tc.key, tc.total)
		if f, err := OpenRawModel(first); err == nil {
			f.Close()
			t.Fatalf("accepted inconsistent shard %+v", tc)
		}
	}
	write(first, 0, "", 3)
	write(second, 1, "embedding", 3)
	write(third, 2, "output", 3)
	if f, err := OpenRawModel(first); err == nil {
		f.Close()
		t.Fatal("accepted fewer tensors than declared by the complete shard set")
	}
}

func TestOpenRawModelSingleFile(t *testing.T) {
	p := filepath.Join(t.TempDir(), "single.gguf")
	if err := WriteFile(p, &File{Tensors: map[string]*tensor.Tensor{
		"x": tensor.FromFloat32(tensor.Shape{1}, []float32{1}),
	}}); err != nil {
		t.Fatal(err)
	}
	h, err := OpenRawModel(p)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	if len(h.Tensors) != 1 {
		t.Fatal("missing single-file tensor")
	}
}
