package vision_test

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func writeTinyQwenProjector(path string) error {
	return writeQwenProjector(path, 8, 1, 16, gguf.F32)
}

func writeQwenProjector(path string, width, head, hidden int, format gguf.QuantType) error {
	const patch, output = 2, 6
	metadata := map[string]any{
		"general.architecture": "clip", "clip.has_vision_encoder": true,
		"clip.projector_type": "qwen3vl_merger", "clip.vision.embedding_length": uint32(width),
		"clip.vision.feed_forward_length": uint32(hidden), "clip.vision.attention.head_count": uint32(head),
		"clip.vision.projection_dim": uint32(output), "clip.vision.patch_size": uint32(patch),
		"clip.vision.image_size": uint32(4), "clip.vision.block_count": uint32(1),
		"clip.vision.image_min_pixels": uint32(16), "clip.vision.image_max_pixels": uint32(256),
		"clip.vision.attention.layer_norm_epsilon": float32(1e-6),
		"clip.vision.image_mean":                   []any{float32(.5), float32(.5), float32(.5)},
		"clip.vision.image_std":                    []any{float32(.5), float32(.5), float32(.5)},
	}
	tensors := make(map[string]*tensor.Tensor)
	add := func(name string, shape tensor.Shape, fill func(int) float32) {
		t := tensor.New(tensor.F32, shape)
		if fill != nil {
			data := t.Storage().F32()
			for i := range data {
				data[i] = fill(i)
			}
		}
		tensors[name] = t
	}
	ones := func(int) float32 { return 1 }
	mixed := func(i int) float32 { return float32(i%17-8) / 128 }
	linear := func(name string, out, in int) {
		add(name+".weight", tensor.Shape{out, in}, mixed)
		add(name+".bias", tensor.Shape{out}, nil)
	}
	for _, name := range []string{"v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln"} {
		add(name+".weight", tensor.Shape{width}, ones)
		add(name+".bias", tensor.Shape{width}, nil)
	}
	linear("v.blk.0.attn_qkv", 3*width, width)
	linear("v.blk.0.attn_out", width, width)
	linear("v.blk.0.ffn_up", hidden, width)
	linear("v.blk.0.ffn_down", width, hidden)
	linear("mm.0", 4*width, 4*width)
	linear("mm.2", output, 4*width)
	add("v.patch_embd.weight", tensor.Shape{width, 3, patch, patch}, mixed)
	add("v.patch_embd.weight.1", tensor.Shape{width, 3, patch, patch}, mixed)
	add("v.patch_embd.bias", tensor.Shape{width}, nil)
	add("v.position_embd.weight", tensor.Shape{4, width}, mixed)
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	formats := make(map[string]gguf.QuantType)
	for _, key := range []string{"attn_qkv", "attn_out", "ffn_up", "ffn_down"} {
		formats["v.blk.0."+key+".weight"] = format
	}
	err = gguf.WriteQuantized(f, &gguf.File{Metadata: metadata, Tensors: tensors}, formats)
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}

func ExampleQwenVisionProjector() {
	dir, err := os.MkdirTemp("", "goai-qwen-vision-example")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "mmproj.gguf")
	if err := writeTinyQwenProjector(path); err != nil {
		panic(err)
	}
	projector, err := vision.OpenQwenVisionProjector(path)
	if err != nil {
		panic(err)
	}
	defer projector.Close()
	img := image.NewNRGBA(image.Rect(0, 0, 8, 4))
	tokens, grid, err := projector.Project(backend.NewContext().WithBackend(backend.Reference()), img)
	if err != nil {
		panic(err)
	}
	fmt.Println(tokens.Shape(), grid)
	// Output: (2, 6) (2,1)
}

func TestQwenVisionRectangularTiles(t *testing.T) {
	path := filepath.Join(t.TempDir(), "projector.gguf")
	if err := writeTinyQwenProjector(path); err != nil {
		t.Fatal(err)
	}
	projector, err := vision.OpenQwenVisionProjector(path)
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Close()
	ctx := backend.NewContext().WithBackend(backend.Reference())
	img := image.NewNRGBA(image.Rect(15, 21, 28, 27))
	for y := img.Rect.Min.Y; y < img.Rect.Max.Y; y++ {
		for x := img.Rect.Min.X; x < img.Rect.Max.X; x++ {
			img.SetNRGBA(x, y, color.NRGBA{R: uint8(x * 7), G: uint8(y * 10), A: 255})
		}
	}
	got, grid, err := projector.Project(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if grid != image.Pt(3, 2) || !got.Shape().Equal(tensor.Shape{6, 6}) {
		t.Fatalf("got shape %v and grid %v", got.Shape(), grid)
	}
	for i, v := range got.Storage().F32() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("nonfinite projected feature %d: %v", i, v)
		}
	}
	other, _, err := projector.Project(ctx, image.NewUniform(color.White))
	if err == nil || other != nil {
		t.Fatal("expected an error for an unbounded image")
	}
}
