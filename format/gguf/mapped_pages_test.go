package gguf

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/jxsl13/goai/tensor"
)

func TestMappedTensorPages(t *testing.T) {
	dir := t.TempDir()
	page := os.Getpagesize()
	var first string
	for i := range 2 {
		path := filepath.Join(dir, fmt.Sprintf("model-%05d-of-00002.gguf", i+1))
		if i == 0 {
			first = path
		}
		f := &File{Metadata: map[string]any{"split.no": uint16(i), "split.count": uint16(2), "split.tensors.count": int32(2)}, Tensors: map[string]*tensor.Tensor{
			fmt.Sprint(i): tensor.New(tensor.F32, tensor.Shape{page/4 + 9}),
		}}
		if err := WriteFile(path, f); err != nil {
			t.Fatal(err)
		}
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(path, info.Size()+int64(page)); err != nil {
			t.Fatal(err)
		}
	}
	h, err := OpenRawModel(first)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	single, err := OpenRaw(first)
	if err != nil {
		t.Fatal(err)
	}
	defer single.Close()
	if single.owner == nil || len(single.owner.mappings) == 0 {
		t.Skip("file mapping unavailable")
	}
	for name, qt := range h.Tensors {
		pages, offset, ok := h.MappedTensorPages(name)
		if !ok || len(pages)%page != 0 || cap(pages) != len(pages) || uintptr(unsafe.Pointer(&pages[0]))%uintptr(page) != 0 ||
			offset < 0 || offset+len(qt.Data) > len(pages) || &pages[offset] != &qt.Data[0] {
			t.Fatalf("invalid page view for %q", name)
		}
	}
	h.Tensors["copy"] = QuantTensor{Data: make([]byte, 32)}
	for _, name := range []string{"missing", "copy"} {
		if _, _, ok := h.MappedTensorPages(name); ok {
			t.Fatalf("accepted %q", name)
		}
	}
	if err := h.Close(); err != nil {
		t.Fatal(err)
	}
	if _, _, ok := h.MappedTensorPages("0"); ok {
		t.Fatal("returned unmapped pages after close")
	}
}

func TestMappedTensorPagesPartialFileAndBuffered(t *testing.T) {
	path := filepath.Join(t.TempDir(), "partial.gguf")
	if err := WriteFile(path, &File{Tensors: map[string]*tensor.Tensor{"x": tensor.New(tensor.F32, tensor.Shape{1})}}); err != nil {
		t.Fatal(err)
	}
	for _, mode := range []LoadMode{LoadBuffered, LoadAuto} {
		h, err := openRawFile(path, mode)
		if err != nil {
			t.Fatal(err)
		}
		if _, _, ok := h.MappedTensorPages("x"); ok {
			t.Fatal("returned a partial or buffered page")
		}
		if err := h.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
