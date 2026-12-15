package main

import (
	"fmt"
	"io"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestControlVectorOptions(t *testing.T) {
	parse := func(args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, noEnvironment)
	}
	cfg, err := parse("--control-vector", "a.gguf,b.gguf", "--control-vector-scaled", "c.gguf:-0.5", "--control-vector-layer-range", "3", "7", "--port", "9000")
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(cfg.control.files) != "[{a.gguf 1} {b.gguf 1} {c.gguf -0.5}]" || cfg.control.first != 3 || cfg.control.last != 7 || cfg.port != 9000 {
		t.Fatalf("parsed %+v, port %d", cfg.control, cfg.port)
	}
	for _, args := range [][]string{
		{"--control-vector-layer-range", "3"},
		{"--control-vector-layer-range", "a", "b"},
		{"--control-vector-scaled", "c.gguf"},
		{"--control-vector", ""},
	} {
		if _, err := parse(args...); err == nil {
			t.Errorf("%v accepted", args)
		}
	}
	// The joined range stops at "--".
	if got := joinLayerRange([]string{"--", "--control-vector-layer-range", "1", "2"}); len(got) != 4 {
		t.Errorf("joined after --: %q", got)
	}

	dir := t.TempDir()
	write := func(name string, layers ...int) string {
		tensors := map[string]*tensor.Tensor{}
		for _, layer := range layers {
			v := tensor.New(tensor.F32, tensor.Shape{2})
			v.Storage().F32()[0] = float32(layer)
			tensors[fmt.Sprintf("direction.%d", layer)] = v
		}
		path := filepath.Join(dir, name)
		if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: map[string]any{}, Tensors: tensors}); err != nil {
			t.Fatal(err)
		}
		return path
	}
	meta := map[string]any{"general.architecture": "llama", "llama.block_count": uint32(4)}
	vectors := controlVectors{files: []serveScaledFile{{write("a.gguf", 1, 2, 3), 1}, {write("b.gguf", 2), 2}}, first: 2}
	// a steers layers 1-3 with [layer 0], b adds 2·[2 0] to layer 2, and
	// the range from layer 2 drops layer 1.
	if got, err := vectors.directions(meta); err != nil || fmt.Sprint(got) != "[[] [] [6 0] [3 0]]" {
		t.Fatalf("directions %v, %v", got, err)
	}
	vectors.first, vectors.last = 0, 2
	if got, err := vectors.directions(meta); err != nil || fmt.Sprint(got) != "[[] [1 0] [6 0] []]" {
		t.Fatalf("directions through layer 2: %v, %v", got, err)
	}
	if _, err := (controlVectors{files: []serveScaledFile{{write("c.gguf", 5), 1}}}).directions(meta); err == nil {
		t.Fatal("accepted a direction past the model's layers")
	}
	if got, err := (controlVectors{}).directions(meta); got != nil || err != nil {
		t.Fatalf("no vectors: %v, %v", got, err)
	}
}

func TestControlVectorLayout(t *testing.T) {
	path := filepath.Join(t.TempDir(), "control.gguf")
	d := tensor.FromFloat32(tensor.Shape{2}, []float32{1, 2})
	if err := gguf.WriteFile(path, &gguf.File{Version: 3, Tensors: map[string]*tensor.Tensor{"direction.1": d, "direction.2": d}}); err != nil {
		t.Fatal(err)
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "llama", "llama.block_count": uint32(3)}}}
	load := func(first int, scale float32) settings {
		cfg := settings{control: controlVectors{files: []serveScaledFile{{path, scale}}, first: first}}
		if err := cfg.loadAdapters(raw); err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	a, b, off := load(1, 1), load(2, 1), load(1, 0)
	if a.adapterLayout == "" || a.adapterLayout == b.adapterLayout || len(a.adapterOptions) != 1 || off.adapterLayout != "" || len(off.adapterOptions) != 0 {
		t.Fatal("wrong control vector calibration layout")
	}
	if a.validateCPUSettings() == nil {
		t.Fatal("automatic CPU fallback ignored control vectors")
	}
}
