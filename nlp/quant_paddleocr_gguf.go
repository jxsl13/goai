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
	q, err := quantLlamaArchFromGGUF("paddleocr", meta, tensors, compactEmbedding)
	if err != nil {
		return nil, err
	}
	if err := checkPaddleOCRRopeSections(meta, q); err != nil {
		return nil, err
	}
	return q, nil
}

func checkPaddleOCRRopeSections(meta map[string]any, q *QuantLlama) error {
	sections, ok := meta["paddleocr.rope.dimension_sections"].([]any)
	if !ok || len(q.Blocks) == 0 || q.Blocks[0].Wq == nil || q.Config.Heads <= 0 {
		return fmt.Errorf("nlp: PaddleOCR GGUF needs paddleocr.rope.dimension_sections")
	}
	total := 0
	for _, s := range sections {
		var n int
		switch v := s.(type) {
		case int32:
			n = int(v)
		case uint32:
			n = int(v)
		default:
			return fmt.Errorf("nlp: PaddleOCR rope section %v (%T) is not an integer", s, s)
		}
		if n < 0 {
			return fmt.Errorf("nlp: PaddleOCR rope section %d is negative", n)
		}
		total += n
	}
	headDim := q.Blocks[0].Wq.Out / q.Config.Heads
	if 2*total != headDim {
		return fmt.Errorf("nlp: PaddleOCR rope sections cover %d of %d head channels", 2*total, headDim)
	}
	return nil
}
