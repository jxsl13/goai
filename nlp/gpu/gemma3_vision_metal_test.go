//go:build darwin && cgo

package gpu

import (
	"image"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func TestGenerateGemma3ImageRejectsOtherDecoders(t *testing.T) {
	rows := tensor.New(tensor.F32, tensor.Shape{4, 8})
	if _, err := GenerateGemma3Image(nil, nil, nil, rows, 1, nil); err == nil {
		t.Fatal("accepted a nil decoder")
	}
	if _, err := GenerateGemma3Image(&Decoder{d: 8}, nil, nil, rows, 1, nil); err == nil {
		t.Fatal("accepted a decoder that is not Gemma 3")
	}
}

// TestGemma3ImageCheckpoint answers about a solid red 224-pixel square with
// ggml-org/gemma-3-4b-it-GGUF (Q4_K_M and mmproj-model-f16) and compares the
// greedy reply with llama-server b13171's: "The image is a solid shade of
// red." Its last word leads " bright" by 1.3 nats there; attending to the
// image causally instead answers "a solid shade of bright red".
func TestGemma3ImageCheckpoint(t *testing.T) {
	model, projectorPath := os.Getenv("GOAI_GEMMA3_GGUF"), os.Getenv("GOAI_GEMMA3_MMPROJ")
	if model == "" || projectorPath == "" {
		t.Skip("set GOAI_GEMMA3_GGUF and GOAI_GEMMA3_MMPROJ to gemma-3-4b-it-Q4_K_M.gguf and its mmproj-model-f16.gguf")
	}
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw, err := gguf.OpenRawModelShards(model, nil, gguf.LoadMmap)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewMetalFromGGUF(raw, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	projector, err := vision.OpenGemma3VisionProjector(projectorPath)
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Close()
	device, _ := backend.Get(backend.Metal)
	img := image.NewNRGBA(image.Rect(0, 0, 224, 224))
	for i := 0; i < len(img.Pix); i += 4 {
		copy(img.Pix[i:], []uint8{220, 20, 20, 255})
	}
	embeddings, err := projector.Project(backend.NewContext().WithBackend(device), img)
	if err != nil {
		t.Fatal(err)
	}
	// "<bos><start_of_turn>user\n<start_of_image>", then
	// "<end_of_image>What color is this image? Answer in one sentence.<end_of_turn>\n<start_of_turn>model\n".
	prefix := []int{2, 105, 2364, 107, 255999}
	suffix := []int{256000, 3689, 2258, 563, 672, 2471, 236881, 25685, 528, 886, 13315, 236761, 106, 107, 105, 4368, 107}
	got, err := GenerateGemma3Image(d, prefix, suffix, embeddings, 9, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{818, 2471, 563, 496, 5139, 23791, 529, 2604, 236761}; !slices.Equal(got, want) {
		t.Fatalf("greedy reply %v, llama-server %v", got, want)
	}
	checkImageSession(t, d, embeddings, image.Point{}, prefix, suffix)
}
