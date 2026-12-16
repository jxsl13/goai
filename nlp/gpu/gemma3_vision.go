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
	if d == nil || !d.gemma3Images || d.ops.name != string(backend.Metal) || d.metalKVLayout.pages != 0 {
		return nil, fmt.Errorf("nlp/gpu: image generation requires a Gemma 3 Metal decoder with a contiguous cache")
	}
	if embeddings == nil || embeddings.Dtype() != tensor.F32 || embeddings.Ndim() != 2 || embeddings.Shape()[1] != d.d {
		return nil, fmt.Errorf("nlp/gpu: Gemma 3 image embeddings must be float32 rows of width %d", d.d)
	}
	tokens := embeddings.Shape()[0]
	if tokens < 1 || tokens > d.maxLen || len(prefix) > d.maxLen-tokens || len(suffix) > d.maxLen-tokens-len(prefix) {
		return nil, fmt.Errorf("nlp/gpu: Gemma 3 image prompt exceeds the decoder context")
	}
	for _, text := range [][]int{prefix, suffix} {
		for _, token := range text {
			if token < 0 || token >= d.v {
				return nil, fmt.Errorf("nlp/gpu: invalid token %d in Gemma 3 image prompt", token)
			}
		}
	}
	generated := min(maxNew, d.maxLen-tokens-len(prefix)-len(suffix))
	if generated <= 0 {
		return nil, nil
	}
	if len(prefix) > 0 {
		if err := d.runPrefill(prefix, 0, true, true, nil); err != nil {
			return nil, err
		}
	}
	data := embeddings.Contiguous()
	image := data.Storage().F32()[data.Offset():][:tokens*d.d]
	// The whole image is one chunk, so every image row sees all the others.
	if err := d.runPrefillChunk(nil, len(prefix), true, len(suffix) > 0, prefillResult{image: image, bidirectional: true}); err != nil {
		return nil, err
	}
	pos := len(prefix) + tokens
	if len(suffix) > 0 {
		if err := d.runPrefill(suffix, pos, true, false, nil); err != nil {
			return nil, err
		}
	}
	return d.sampleAfterImage(prefix, suffix, pos+len(suffix), generated, sampler, prefillResult{}, opts)
}
