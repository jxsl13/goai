package nlp_test

import (
	"bytes"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// paddleOCRGGUF relabels a Qwen2-style quantized GGUF as a PaddleOCR text
// decoder with the given rotary sections. The bias-free Qwen2 layout and the
// NEOX rotary layout are exactly what a PaddleOCR-VL decoder stores.
func paddleOCRGGUF(t *testing.T, sections []any) *gguf.RawFile {
	t.Helper()
	m := newQwen2StyleLlama(t)
	for _, b := range m.Blocks {
		b.Bq, b.Bk, b.Bv = nil, nil, nil
	}
	rf, err := gguf.ReadRaw(bytes.NewReader(quantQwenGGUFBytes(t, m, nlp.Qwen2ToGGUF)))
	if err != nil {
		t.Fatal(err)
	}
	meta := map[string]any{}
	for k, v := range rf.Metadata {
		meta[strings.Replace(k, "qwen2.", "paddleocr.", 1)] = v
	}
	meta["general.architecture"] = "paddleocr"
	if sections != nil {
		meta["paddleocr.rope.dimension_sections"] = sections
	}
	return &gguf.RawFile{Metadata: meta, Tensors: maps.Clone(rf.Tensors)}
}

// TestQuantPaddleOCRFromGGUF checks that the PaddleOCR text decoder is the
// NEOX-rotary dense decoder: on identical weights it must give the Qwen2
// loader's logits bit for bit, and the architecture dispatch must reach it.
func TestQuantPaddleOCRFromGGUF(t *testing.T) {
	rf := paddleOCRGGUF(t, []any{int32(2), int32(1), int32(1), int32(0)}) // head width 8
	checkQuantGGUFDispatch[*nlp.QuantLlama](t, rf)
	q, err := nlp.QuantPaddleOCRFromGGUF(rf.Metadata, rf.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	qwen := map[string]any{}
	for k, v := range rf.Metadata {
		qwen[strings.Replace(k, "paddleocr.", "qwen2.", 1)] = v
	}
	qwen["general.architecture"] = "qwen2"
	ref, err := nlp.QuantQwen2FromGGUF(qwen, rf.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	toks := []int{2, 7, 0, 4, 9}
	got, err := q.Forward(backend.NewContext(), toks)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ref.Forward(backend.NewContext(), toks)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Contiguous().Storage().F32(), want.Contiguous().Storage().F32()) {
		t.Fatal("PaddleOCR logits differ from the NEOX dense decoder on the same weights")
	}
}

// TestQuantPaddleOCRRejectsRopeSections pins the one condition under which
// text-only M-RoPE equals NEOX RoPE: the sections must cover half the head.
func TestQuantPaddleOCRRejectsRopeSections(t *testing.T) {
	for name, sections := range map[string][]any{
		"missing":  nil,
		"short":    {int32(1), int32(1), int32(1), int32(0)},
		"long":     {int32(2), int32(2), int32(1), int32(0)},
		"negative": {int32(5), int32(-1), int32(0), int32(0)},
		"float":    {float32(4), int32(0), int32(0), int32(0)},
	} {
		rf := paddleOCRGGUF(t, sections)
		if q, err := nlp.QuantPaddleOCRFromGGUF(rf.Metadata, rf.Tensors); err == nil {
			q.Close()
			t.Errorf("%s rope sections were accepted", name)
		}
	}
}

func TestQuantPaddleOCRValidatesRopeBeforeLoadingWeights(t *testing.T) {
	rf := paddleOCRGGUF(t, []any{int32(2), int32(1), int32(1), int32(0)})
	rf.Metadata["paddleocr.rope.dimension_count"] = uint32(4)
	delete(rf.Tensors, "token_embd.weight")
	if _, err := nlp.QuantPaddleOCRFromGGUF(rf.Metadata, rf.Tensors); err == nil || !strings.Contains(err.Error(), "rotary width") {
		t.Fatalf("expected the partial rotary width error before loading weights, got %v", err)
	}
}

// TestPaddleOCRTextMatchesLlamaCpp replays greedy continuations that
// llama.cpp produced from the real PaddleOCR-VL-1.5 GGUF on fixed token ids.
// Set GOAI_PADDLEOCR_MODEL to the GGUF to run it. Each step is teacher forced
// on llama.cpp's own tokens, so one near tie cannot cascade; at most one step
// in twenty may pick a different token.
func TestPaddleOCRTextMatchesLlamaCpp(t *testing.T) {
	path := os.Getenv("GOAI_PADDLEOCR_MODEL")
	if path == "" {
		t.Skip("set GOAI_PADDLEOCR_MODEL to a PaddleOCR-VL-1.5 GGUF")
	}
	b, err := os.ReadFile(filepath.Join("testdata", "paddleocr", "text_greedy_llamacpp.json"))
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Cases []struct {
			Prompt string
			IDs    []int
			Greedy []int
		}
	}
	if err := json.Unmarshal(b, &golden); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	steps, misses := 0, 0
	for _, c := range golden.Cases {
		for i, want := range c.Greedy {
			out, err := m.Generate(append(slices.Clone(c.IDs), c.Greedy[:i]...), 1, nlp.Greedy())
			if err != nil {
				t.Fatal(err)
			}
			steps++
			if got := out[len(out)-1]; got != want {
				misses++
				t.Logf("%q step %d: token %d, llama.cpp %d", c.Prompt, i, got, want)
			}
		}
	}
	if steps < 40 || misses*20 > steps {
		t.Fatalf("%d of %d teacher-forced steps differ from llama.cpp", misses, steps)
	}
	t.Logf("%d of %d teacher-forced steps match llama.cpp", steps-misses, steps)
}
