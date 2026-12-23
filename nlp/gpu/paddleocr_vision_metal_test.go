//go:build darwin && cgo

package gpu

import (
	"encoding/json"
	"image"
	_ "image/png"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/vision"
)

// paddleOCRImageRef is written by scripts/golden_paddleocr_image.py: the
// native Transformers PaddleOCR-VL in float64 on testdata/paddleocr_line.png.
// llama.cpp b13304 on Metal also matched the prefix, suffix and greedy IDs
// (175 input positions including the 27×6 image grid).
type paddleOCRImageRef struct {
	Prefix    []int     `json:"prefix"`
	Suffix    []int     `json:"suffix"`
	Grid      [2]int    `json:"grid"`
	EOS       int       `json:"eos"`
	TopIDs    []int     `json:"top_ids"`
	TopLogits []float64 `json:"top_logits"`
	Greedy    []int     `json:"greedy"`
}

// TestPaddleOCRImageMetal reads a rendered invoice line with PaddleOCR-VL-1.5
// on Metal and checks it against Transformers. Set GOAI_PADDLEOCR_MODEL and
// GOAI_PADDLEOCR_MMPROJ to the BF16 GGUF and its mmproj to run it.
//
// The answer alone is a weak check: OCR survives swapped image axes. The
// first-step logits are the sharp one. Against the float64 reference they
// differ by about 0.004, while swapping the height and width positions moves
// them by 0.3. Both Metal load paths run: the mapped GGUF projects Q, K and V
// separately, and the in-memory model uses the fused projection.
func TestPaddleOCRImageMetal(t *testing.T) {
	modelPath, projectorPath := os.Getenv("GOAI_PADDLEOCR_MODEL"), os.Getenv("GOAI_PADDLEOCR_MMPROJ")
	if modelPath == "" || projectorPath == "" || !metal.Available() {
		t.Skip("requires Metal, the PaddleOCR-VL-1.5 GGUF and its mmproj")
	}
	var ref paddleOCRImageRef
	data, err := os.ReadFile("testdata/paddleocr_image_ref.json")
	if err == nil {
		err = json.Unmarshal(data, &ref)
	}
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/paddleocr_line.png")
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	_ = f.Close()
	if err != nil {
		t.Fatal(err)
	}
	projector, err := vision.OpenPaddleOCRProjector(projectorPath)
	if err != nil {
		t.Fatal(err)
	}
	defer projector.Close()
	rows, grid, err := projector.Project(nil, img)
	if err != nil {
		t.Fatal(err)
	}
	if grid != image.Pt(ref.Grid[0], ref.Grid[1]) {
		t.Fatalf("tile grid %v, reference %v", grid, ref.Grid)
	}
	raw, err := gguf.OpenRawModel(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tokenizer, err := nlp.SPMFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	// The model's chat template with one image and the "OCR:" task prompt.
	prefix := tokenizer.EncodeSpecial("<|begin_of_sentence|>User: <|IMAGE_START|>")
	suffix := tokenizer.EncodeSpecial("<|IMAGE_END|>OCR:\nAssistant:\n")
	if !slices.Equal(prefix, ref.Prefix) || !slices.Equal(suffix, ref.Suffix) {
		t.Fatalf("prompt ids %v | %v, reference %v | %v", prefix, suffix, ref.Prefix, ref.Suffix)
	}
	if stop := tokenizer.EncodeSpecial("</s>"); !slices.Equal(stop, []int{ref.EOS}) {
		t.Fatalf("</s> encodes to %v, reference %d", stop, ref.EOS)
	}
	const want = "Invoice No. 1968\nTotal: 42.50 EUR"
	if got := tokenizer.Decode(ref.Greedy[:len(ref.Greedy)-1]); got != want {
		t.Fatalf("reference answer %q, want %q", got, want)
	}

	run := func(t *testing.T, model *Decoder) {
		if _, err := GeneratePaddleOCRImage(model, prefix, suffix, rows, grid, 1); err != nil {
			t.Fatal(err)
		}
		logits := make([]float32, model.v)
		if err := model.logits.b.DownloadF32(logits); err != nil {
			t.Fatal(err)
		}
		var worst float64
		for i, id := range ref.TopIDs {
			worst = max(worst, math.Abs(float64(logits[id])-ref.TopLogits[i]))
		}
		t.Logf("max |logit - reference| over the top %d tokens: %.4f", len(ref.TopIDs), worst)
		if worst > 0.03 {
			t.Errorf("first-step logits differ from Transformers by %.4f, want <= 0.03", worst)
		}
		out, err := GeneratePaddleOCRImage(model, prefix, suffix, rows, grid, 2*len(ref.Greedy), nlp.WithEOS(ref.EOS))
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(out, ref.Greedy) {
			t.Errorf("greedy answer %q, Transformers reads %q", tokenizer.Decode(out), strings.TrimSpace(want))
		}
	}
	t.Run("mapped", func(t *testing.T) {
		model, err := NewMetalFromGGUF(raw, 2048)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Release()
		if model.blocks[0].wqkv != nil {
			t.Fatal("mapped weights were fused; the separate projection path is untested")
		}
		run(t, model)
	})
	t.Run("fused", func(t *testing.T) {
		quant, err := nlp.QuantPaddleOCRFromGGUF(raw.Metadata, raw.Tensors)
		if err != nil {
			t.Fatal(err)
		}
		quant.Config.Ctx = 2048
		model, err := NewQuantMetal(quant)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Release()
		if model.blocks[0].wqkv == nil {
			t.Fatal("in-memory weights were not fused; the fused projection path is untested")
		}
		run(t, model)
	})
}
