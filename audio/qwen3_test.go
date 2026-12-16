package audio

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func tinyProjector(path string) error {
	meta := map[string]any{
		"general.architecture": "clip", "clip.has_audio_encoder": true, "clip.audio.projector_type": "qwen3a",
		"clip.audio.embedding_length": uint32(8), "clip.audio.attention.head_count": uint32(2),
		"clip.audio.feed_forward_length": uint32(16), "clip.audio.num_mel_bins": uint32(128),
		"clip.audio.projection_dim": uint32(12), "clip.audio.block_count": uint32(1),
		"clip.audio.attention.layer_norm_epsilon": float32(1e-5),
	}
	ts := map[string]*tensor.Tensor{}
	add := func(name string, shape ...int) { ts[name] = tensor.New(tensor.F32, tensor.Shape(shape)) }
	for i, in := range []int{1, 2, 2} {
		name := fmt.Sprintf("a.conv2d.%d", i+1)
		add(name+".weight", 2, in, 3, 3)
		add(name+".bias", 2, 1, 1)
	}
	add("a.conv_out.weight", 8, 32)
	add("a.position_embd.weight", 13, 8)
	for _, key := range []string{"a.post_ln", "a.blk.0.ln1", "a.blk.0.ln2"} {
		add(key+".weight", 8)
		add(key+".bias", 8)
	}
	linear := func(name string, out, in int) { add(name+".weight", out, in); add(name+".bias", out) }
	for _, key := range []string{"attn_q", "attn_k", "attn_v", "attn_out"} {
		linear("a.blk.0."+key, 8, 8)
	}
	linear("a.blk.0.ffn_up", 16, 8)
	linear("a.blk.0.ffn_down", 8, 16)
	linear("mm.a.mlp.1", 8, 8)
	linear("mm.a.mlp.2", 12, 8)
	return gguf.WriteFile(path, &gguf.File{Metadata: meta, Tensors: ts})
}

func ExampleQwen3Projector() {
	dir, err := os.MkdirTemp("", "goai-audio")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "mmproj.gguf")
	if err := tinyProjector(path); err != nil {
		panic(err)
	}
	p, err := OpenQwen3Projector(path)
	if err != nil {
		panic(err)
	}
	defer p.Close()
	rows, err := p.Project(nil, make([]float32, SampleRate))
	if err != nil {
		panic(err)
	}
	fmt.Println(rows.Shape(), p.OutputWidth())
	// Output: (13, 12) 12
}

func TestQwen3WindowBoundaries(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mmproj.gguf")
	if err := tinyProjector(path); err != nil {
		t.Fatal(err)
	}
	p, err := OpenQwen3Projector(path)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for frames, want := range map[int]int{1: 1, 8: 1, 9: 2, 99: 13, 100: 13, 101: 14, 800: 104, 801: 105, 1100: 143} {
		got, err := p.Project(nil, make([]float32, frames*hop))
		if err != nil || !slices.Equal([]int(got.Shape()), []int{want, 12}) {
			t.Fatalf("%d frames: %v, %v", frames, got, err)
		}
	}
	if err := p.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Project(nil, make([]float32, SampleRate)); err == nil {
		t.Fatal("closed projector accepted audio")
	}
}

func TestConvColumnsLayout(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	cols := convColumns(x, 1, 2, 3, 2)
	want := []float32{
		0, 0, 0, 0, 1, 3, 0, 7, 9, 0, 0, 0, 0, 2, 4, 0, 8, 10,
		0, 0, 0, 3, 5, 0, 9, 11, 0, 0, 0, 0, 4, 6, 0, 10, 12, 0,
	}
	if !slices.Equal(cols.Storage().F32(), want) {
		t.Fatalf("columns %v", cols.Storage().F32())
	}
}
