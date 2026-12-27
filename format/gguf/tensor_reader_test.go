package gguf

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/jxsl13/goai/tensor"
)

// writeReaderShards writes a header-only first shard and two shards with
// tensors of different sizes.
func writeReaderShards(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	path := func(i int) string { return filepath.Join(dir, fmt.Sprintf("model-%05d-of-00003.gguf", i+1)) }
	for i := range 3 {
		f := &File{Metadata: map[string]any{
			"split.no": uint16(i), "split.count": uint16(3), "split.tensors.count": int32(4),
		}, Tensors: map[string]*tensor.Tensor{}}
		for j := range min(i, 1) * 2 {
			values := make([]float32, 5+4000*i+j)
			for k := range values {
				values[k] = float32(1000*i + 100*j + k)
			}
			f.Tensors[fmt.Sprintf("t%d%d", i, j)] = tensor.FromFloat32(tensor.Shape{len(values)}, values)
		}
		if err := WriteFile(path(i), f); err != nil {
			t.Fatal(err)
		}
	}
	return path(0)
}

func TestTensorReaderMatchesCheckpoint(t *testing.T) {
	path := writeReaderShards(t)
	for name, mode := range map[string]LoadMode{"auto": LoadAuto, "buffered": LoadBuffered} {
		t.Run(name, func(t *testing.T) {
			h, err := OpenRawModel(path, mode)
			if err != nil {
				t.Fatal(err)
			}
			defer h.Close()
			r, err := h.OpenTensorReader()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			if mapped := len(h.owner.mappings); len(r.files) != mapped {
				t.Fatalf("opened %d files for %d mappings", len(r.files), mapped)
			}
			for key, want := range h.Tensors {
				section, err := r.Section(key)
				if err != nil {
					t.Fatal(err)
				}
				if section.Size() != int64(len(want.Data)) {
					t.Fatalf("%s has %d bytes, want %d", key, section.Size(), len(want.Data))
				}
				got := make([]byte, len(want.Data)-7)
				if _, err := section.ReadAt(got, 7); err != nil || !bytes.Equal(got, want.Data[7:]) {
					t.Fatalf("%s differs from the mapping: %v", key, err)
				}
				if n, err := section.ReadAt(got, 8); n != len(got)-1 || err != io.EOF {
					t.Fatalf("%s: a read past the end returned %d, %v", key, n, err)
				}
			}
			if _, err := r.Section("absent"); err == nil {
				t.Fatal("found an absent tensor")
			}
		})
	}
}

func TestTensorReaderRejectsChangedFile(t *testing.T) {
	path := writeReaderShards(t)
	h, err := OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	if len(h.owner.mappings) == 0 {
		t.Skip("checkpoint is not mapped")
	}
	if err := os.Chtimes(path, time.Time{}, time.Now().Add(time.Hour)); err != nil {
		t.Fatal(err)
	}
	if r, err := h.OpenTensorReader(); err == nil {
		r.Close()
		t.Fatal("opened a checkpoint that changed")
	}
}
