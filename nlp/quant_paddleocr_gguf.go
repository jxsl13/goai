package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
)

// QuantPaddleOCRFromGGUF loads the text decoder of a PaddleOCR-VL GGUF
// (general.architecture "paddleocr"), the ERNIE-4.5-0.3B language model that
// reads PaddleOCR-VL's image tokens.
//
// The decoder is a Llama-style stack: RMSNorm, grouped-query attention with a
// head width decoupled from the embedding width, a SwiGLU feed-forward and an
// untied output head. Its rotary embedding is multimodal (M-RoPE): the
// rope.dimension_sections split each head's frequency pairs between a temporal,
// a height and a width position. Every section reads the same position for
// text tokens, so text-only decoding is NEOX-style RoPE and this loader runs it
// on the shared dense path. The sections must cover exactly half the head width,
// or the equivalence does not hold and the file is rejected.
func QuantPaddleOCRFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
	return quantPaddleOCRFromGGUF(meta, tensors, false)
}

func quantPaddleOCRFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor, compactEmbedding bool) (*QuantLlama, error) {
	return quantLlamaArchFromGGUF("paddleocr", meta, tensors, compactEmbedding)
}

func checkPaddleOCRRopeSections(meta map[string]any, query gguf.QuantTensor, heads int) ([4]int, error) {
	var out [4]int
	sections, ok := meta["paddleocr.rope.dimension_sections"].([]any)
	if !ok || len(sections) == 0 || len(sections) > len(out) {
		return out, fmt.Errorf("nlp: PaddleOCR GGUF needs paddleocr.rope.dimension_sections")
	}
	if len(query.Shape) != 2 || query.Shape[0] <= 0 || query.Shape[0]%heads != 0 {
		return out, fmt.Errorf("nlp: PaddleOCR query projection shape %v does not have %d heads", query.Shape, heads)
	}
	headDim := query.Shape[0] / heads
	rotaryDim, err := metaOptionalPositiveInt(meta, "paddleocr.rope.dimension_count", headDim)
	if err != nil {
		return out, err
	}
	if rotaryDim != headDim {
		return out, fmt.Errorf("nlp: PaddleOCR rotary width %d does not match head width %d", rotaryDim, headDim)
	}
	total := 0
	for i, s := range sections {
		var n int
		switch v := s.(type) {
		case int32:
			n = int(v)
		case uint32:
			n = int(v)
		default:
			return out, fmt.Errorf("nlp: PaddleOCR rope section %v (%T) is not an integer", s, s)
		}
		if n < 0 {
			return out, fmt.Errorf("nlp: PaddleOCR rope section %d is negative", n)
		}
		out[i] = n
		total += n
	}
	if 2*total != headDim {
		return out, fmt.Errorf("nlp: PaddleOCR rope sections cover %d of %d head channels", 2*total, headDim)
	}
	return out, nil
}
