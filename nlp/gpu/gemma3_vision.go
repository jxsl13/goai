package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// GenerateGemma3Image places image embeddings (one row of the model width
// per image token, such as vision.Gemma3VisionProjector returns) between
// prefix and suffix and samples up to maxNew tokens. As in llama.cpp, the
// image rows attend to each other in both directions and are not scaled like
// token embeddings. A nil sampler uses device argmax. Sampler history holds
// the text prompt and generated tokens, without the image.
func GenerateGemma3Image(d *Decoder, prefix, suffix []int, embeddings *tensor.Tensor, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	return generateGemma3Image(d, nil, prefix, suffix, embeddings, maxNew, sampler, opts...)
}

func generateGemma3Image(d *Decoder, session *ImageSession, prefix, suffix []int, embeddings *tensor.Tensor, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	if d == nil || !d.gemma3Images || d.ops.name != string(backend.Metal) || d.metalKVLayout.pages != 0 {
		return nil, fmt.Errorf("nlp/gpu: image generation requires a Gemma 3 Metal decoder with a contiguous cache")
	}
	return d.generateEmbedded(prefix, suffix, embeddings, maxNew, sampler, true, session, opts...)
}
