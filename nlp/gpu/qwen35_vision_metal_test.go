//go:build darwin && cgo

package gpu

import (
	"encoding/json"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func TestQwen35ImageCheckpoint(t *testing.T) {
	modelPath := os.Getenv("GOAI_QWEN35_VISION_MODEL")
	projectorPath := os.Getenv("GOAI_QWEN35_VISION_PROJECTOR")
	imagePath := os.Getenv("GOAI_QWEN35_VISION_IMAGE")
	if modelPath == "" || projectorPath == "" || imagePath == "" || !metal.Available() {
		t.Skip("requires Metal, a Qwen3.5 GGUF, its projector and a test image")
	}
	projector, err := vision.OpenQwenVisionProjector(projectorPath)
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Close()
	f, err := os.Open(imagePath)
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	_ = f.Close()
	if err != nil {
		t.Fatal(err)
	}
	device, ok := backend.Get(backend.Metal)
	if !ok {
		t.Fatal("Metal backend unavailable")
	}
	started := time.Now()
	features, grid, err := projector.Project(backend.NewContext().WithBackend(device), img)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("projected %v image tiles in %v", grid, time.Since(started))
	raw, err := gguf.OpenRawModel(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	model, err := NewQuantQwen35MetalFromGGUF(raw, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Release()
	const question = "What color is most of the picture? Answer with one color word."
	const before = "<|im_start|>user\n<|vision_start|>"
	const after = "<|vision_end|>" + question + "<|im_end|>\n<|im_start|>assistant\n"
	stop := tokenizer.EncodeSpecial("<|im_end|>")
	result, err := GenerateQwen35Image(model, tokenizer.EncodeSpecial(before), tokenizer.EncodeSpecial(after),
		features, grid, 24, nil, nlp.WithEOS(stop...))
	if err != nil {
		t.Fatal(err)
	}
	if len(result) > 0 && len(stop) == 1 && result[len(result)-1] == stop[0] {
		result = result[:len(result)-1]
	}
	text := tokenizer.Decode(result)
	jsonText, err := json.Marshal(text)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("GOAI_VISION_OUTPUT=%s", jsonText)
	t.Logf("GOAI_VISION_TOKENS=%v", result)
	if !strings.Contains(strings.ToLower(text), "red") {
		t.Fatalf("expected a red image description, got %q", text)
	}
	checkImageSession(t, model, features, grid, tokenizer.EncodeSpecial(before), tokenizer.EncodeSpecial(after))
}

func TestQwen35ImageSingleTileAsText(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	path := filepath.Join(t.TempDir(), "qwen.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	err = testutil.EncodeQwen35GGUF(f)
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	d.qwen35.visionSections = [4]int{(d.half + 2) / 3, (d.half + 1) / 3, d.half / 3, 0}
	input := []int{1, 2, 3, 4}
	want, err := d.Generate(input, 3, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	vector := tensor.New(tensor.F32, tensor.Shape{1, d.d})
	if err := d.gatherEmbeddings(vector.Storage().F32(), input[1:2]); err != nil {
		t.Fatal(err)
	}
	got, err := GenerateQwen35Image(d, input[:1], input[2:], vector, image.Pt(1, 1), 3, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want[len(input):]) {
		t.Fatalf("single tile generated %v, ordinary token generated %v", got, want[len(input):])
	}
	// A sampler sees the text tokens and downloads the logits; a greedy one
	// matches the device argmax.
	recorder := &historySampler{inner: nlp.Greedy()}
	sampled, err := GenerateQwen35Image(d, input[:1], input[2:], vector, image.Pt(1, 1), 3, recorder)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(sampled, got) {
		t.Fatalf("greedy sampler generated %v, device argmax %v", sampled, got)
	}
	wantHistory := append([]int{input[0], input[2], input[3]}, sampled[:len(sampled)-1]...)
	if len(recorder.histories) != len(sampled) || !slices.Equal(recorder.histories[len(sampled)-1], wantHistory) {
		t.Fatalf("sampler histories %v, want the last to be %v", recorder.histories, wantHistory)
	}
	// A sampler that always picks token 5 decides the output.
	fixed, err := GenerateQwen35Image(d, input[:1], input[2:], vector, image.Pt(1, 1), 3, fixedSampler(5))
	if err != nil || !slices.Equal(fixed, []int{5, 5, 5}) {
		t.Fatalf("fixed sampler generated %v, %v", fixed, err)
	}
	if _, err := GenerateQwen35Image(d, input[:1], input[2:], vector, image.Pt(1, 1), 3, fixedSampler(d.v)); err == nil {
		t.Fatal("accepted a sampled token outside the vocabulary")
	}
	checkImageSession(t, d, vector, image.Pt(1, 1), input[:1], input[2:])
}

type historySampler struct {
	inner     nlp.TokenSampler
	histories [][]int
}

func (h *historySampler) Sample(logits []float64) int { return h.SampleWithHistory(logits, nil) }
func (h *historySampler) SampleWithHistory(logits []float64, history []int) int {
	h.histories = append(h.histories, slices.Clone(history))
	return h.inner.SampleWithHistory(logits, history)
}

type fixedSampler int

func (f fixedSampler) Sample([]float64) int                   { return int(f) }
func (f fixedSampler) SampleWithHistory([]float64, []int) int { return int(f) }
