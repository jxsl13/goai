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

// writeTinyGemma3Projector writes an 8-pixel square tower with 2-pixel
// patches, pooled 2×2 into 4 tokens of width 6. Its feed-forward matrices
// use the swapped names of ggml-org/gemma-3-4b-it-GGUF.
func writeTinyGemma3Projector(path string) error {
	return writeGemma3Projector(path, true, 8, 8, gguf.F32)
}

// writeGemma3Projector names fc1 ffn_down and fc2 ffn_up when swapped, and
// the other way round otherwise, holding the same weights.
func writeGemma3Projector(path string, swapped bool, side, width int, format gguf.QuantType) error {
	const patch, output = 2, 6
	hidden := 2 * width
	metadata := map[string]any{
		"general.architecture": "clip", "clip.has_vision_encoder": true,
		"clip.projector_type": "gemma3", "clip.vision.embedding_length": uint32(width),
		"clip.vision.feed_forward_length": uint32(hidden), "clip.vision.attention.head_count": uint32(2),
		"clip.vision.projection_dim": uint32(output), "clip.vision.patch_size": uint32(patch),
		"clip.vision.image_size": uint32(side), "clip.vision.block_count": uint32(1),
		"clip.vision.projector.scale_factor":       uint32(2),
		"clip.vision.attention.layer_norm_epsilon": float32(1e-6),
		"clip.vision.image_mean":                   []any{float32(.5), float32(.5), float32(.5)},
		"clip.vision.image_std":                    []any{float32(.5), float32(.5), float32(.5)},
	}
	tensors := make(map[string]*tensor.Tensor)
	add := func(name string, shape tensor.Shape, fill func(int) float32) {
		t := tensor.New(tensor.F32, shape)
		data := t.Storage().F32()
		for i := range data {
			data[i] = fill(i)
		}
		tensors[name] = t
	}
	ones := func(int) float32 { return 1 }
	mixed := func(i int) float32 { return float32(i%17-8) / 128 }
	linear := func(name string, out, in int) {
		add(name+".weight", tensor.Shape{out, in}, mixed)
		add(name+".bias", tensor.Shape{out}, mixed)
	}
	for _, name := range []string{"v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln"} {
		add(name+".weight", tensor.Shape{width}, ones)
		add(name+".bias", tensor.Shape{width}, mixed)
	}
	for _, name := range []string{"attn_q", "attn_k", "attn_v", "attn_out"} {
		linear("v.blk.0."+name, width, width)
	}
	fc1, fc2 := "v.blk.0.ffn_up", "v.blk.0.ffn_down"
	if swapped {
		fc1, fc2 = fc2, fc1
	}
	linear(fc1, hidden, width)
	linear(fc2, width, hidden)
	add("v.patch_embd.weight", tensor.Shape{width, 3, patch, patch}, mixed)
	add("v.patch_embd.bias", tensor.Shape{width}, mixed)
	add("v.position_embd.weight", tensor.Shape{(side / patch) * (side / patch), width}, mixed)
	add("mm.soft_emb_norm.weight", tensor.Shape{width}, ones)
	add("mm.input_projection.weight", tensor.Shape{width, output}, mixed)
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	formats := make(map[string]gguf.QuantType)
	for _, key := range []string{"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"} {
		formats["v.blk.0."+key+".weight"] = format
	}
	err = gguf.WriteQuantized(f, &gguf.File{Metadata: metadata, Tensors: tensors}, formats)
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	return err
}

func ExampleGemma3VisionProjector() {
	dir, err := os.MkdirTemp("", "goai-gemma3-vision-example")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "mmproj.gguf")
	if err := writeTinyGemma3Projector(path); err != nil {
		panic(err)
	}
	projector, err := vision.OpenGemma3VisionProjector(path)
	if err != nil {
		panic(err)
	}
	defer projector.Close()
	img := image.NewNRGBA(image.Rect(0, 0, 12, 6))
	embeddings, err := projector.Project(backend.NewContext().WithBackend(backend.Reference()), img)
	if err != nil {
		panic(err)
	}
	fmt.Println(embeddings.Shape(), projector.Tokens())
	// Output: (4, 6) 4
}

// TestGemma3VisionLetterbox checks that an image of the input width but half
// its height is centered on black, like an explicitly letterboxed square.
func TestGemma3VisionLetterbox(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mmproj.gguf")
	if err := writeTinyGemma3Projector(path); err != nil {
		t.Fatal(err)
	}
	projector, err := vision.OpenGemma3VisionProjector(path)
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Close()
	ctx := backend.NewContext().WithBackend(backend.Reference())
	solid := func(w, h int, c color.NRGBA) image.Image {
		img := image.NewNRGBA(image.Rect(3, 5, 3+w, 5+h))
		for y := img.Rect.Min.Y; y < img.Rect.Max.Y; y++ {
			for x := img.Rect.Min.X; x < img.Rect.Max.X; x++ {
				img.SetNRGBA(x, y, c)
			}
		}
		return img
	}
	project := func(img image.Image) []float32 {
		y, err := projector.Project(ctx, img)
		if err != nil {
			t.Fatal(err)
		}
		return y.Storage().F32()
	}
	red := color.NRGBA{R: 200, G: 20, B: 30, A: 255}
	// The 8-pixel input needs no scaling, so only the placement differs.
	square, wide := project(solid(8, 8, red)), project(solid(8, 4, red))
	boxed := image.NewNRGBA(image.Rect(0, 0, 8, 8))
	for y := range 8 {
		for x := range 8 {
			c := color.NRGBA{A: 255}
			if y >= 2 && y < 6 {
				c = red
			}
			boxed.SetNRGBA(x, y, c)
		}
	}
	letterboxed := project(boxed)
	var differ bool
	for i := range wide {
		if math.Abs(float64(wide[i]-letterboxed[i])) > 1e-5 {
			t.Fatalf("2:1 image differs from its letterboxed square at %d: %g vs %g", i, wide[i], letterboxed[i])
		}
		differ = differ || math.Abs(float64(wide[i]-square[i])) > 1e-3
	}
	if !differ {
		t.Fatal("letterboxing had no effect")
	}
	if _, err := projector.Project(ctx, image.NewUniform(color.White)); err == nil {
		t.Fatal("projected an unbounded image")
	}
}

// TestGemma3VisionFeedForwardNames loads both namings of the feed-forward
// matrices (ggml-org's gemma-3-4b-it-GGUF swaps them, its QAT repository
// does not) and expects the same embeddings.
func TestGemma3VisionFeedForwardNames(t *testing.T) {
	ctx := backend.NewContext().WithBackend(backend.Reference())
	img := image.NewNRGBA(image.Rect(0, 0, 8, 8))
	for i := range img.Pix {
		img.Pix[i] = uint8(i * 37)
	}
	var out [2][]float32
	for i, swapped := range []bool{false, true} {
		path := filepath.Join(t.TempDir(), "mmproj.gguf")
		if err := writeGemma3Projector(path, swapped, 8, 8, gguf.F32); err != nil {
			t.Fatal(err)
		}
		projector, err := vision.OpenGemma3VisionProjector(path)
		if err != nil {
			t.Fatalf("swapped %v: %v", swapped, err)
		}
		y, err := projector.Project(ctx, img)
		projector.Close()
		if err != nil {
			t.Fatal(err)
		}
		out[i] = y.Storage().F32()
	}
	for i := range out[0] {
		if out[0][i] != out[1][i] {
			t.Fatalf("embedding %d: %g with standard names, %g with swapped names", i, out[0][i], out[1][i])
		}
	}
}
