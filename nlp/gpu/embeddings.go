package gpu

import (
	"fmt"
	"image"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// GenerateWithEmbeddings inserts causal float32 embedding rows between
// prefix and suffix on a dense decoder with contiguous KV. It returns
// generated token IDs only. Samplers see text tokens in their history.
func GenerateWithEmbeddings(d *Decoder, prefix, suffix []int, embeddings *tensor.Tensor, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	if d == nil || d.eager != nil || d.qwen35 != nil || d.mla || d.hasUncheckpointedRecurrentState() || d.metalKVLayout.pages != 0 {
		return nil, fmt.Errorf("nlp/gpu: projected embeddings require dense attention with contiguous KV")
	}
	return d.generateEmbedded(prefix, suffix, embeddings, maxNew, sampler, false, nil, opts...)
}

func (d *Decoder) generateEmbedded(prefix, suffix []int, embeddings *tensor.Tensor, maxNew int, sampler nlp.TokenSampler, bidirectional bool, session *ImageSession, opts ...nlp.GenerateOption) ([]int, error) {
	if embeddings == nil || embeddings.Dtype() != tensor.F32 || embeddings.Ndim() != 2 || embeddings.Shape()[1] != d.d {
		return nil, fmt.Errorf("nlp/gpu: projected embeddings must be float32 rows of width %d", d.d)
	}
	tokens := embeddings.Shape()[0]
	if tokens < 1 || tokens > d.maxLen || len(prefix) > d.maxLen-tokens || len(suffix) > d.maxLen-tokens-len(prefix) {
		return nil, fmt.Errorf("nlp/gpu: projected prompt exceeds the decoder context")
	}
	for _, text := range [][]int{prefix, suffix} {
		for _, token := range text {
			if token < 0 || token >= d.v {
				return nil, fmt.Errorf("nlp/gpu: invalid token %d in projected prompt", token)
			}
		}
	}
	generated := min(maxNew, d.maxLen-tokens-len(prefix)-len(suffix))
	if generated <= 0 {
		return nil, nil
	}
	pos := len(prefix) + tokens + len(suffix)
	if bidirectional {
		err := session.prefill(prefix, suffix, embeddings, image.Point{}, func() error {
			// Only the image rows can attend to future positions.
			if len(prefix) > 0 {
				if err := d.runPrefill(prefix, 0, true, true, nil); err != nil {
					return err
				}
			}
			return d.runPrefillChunk(nil, len(prefix), true, len(suffix) > 0, prefillResult{embeddings: projectedFloats(embeddings), bidirectional: true})
		})
		if err != nil {
			return nil, err
		}
		if len(suffix) > 0 {
			if err := d.runPrefill(suffix, len(prefix)+tokens, true, false, nil); err != nil {
				return nil, err
			}
		}
	} else if err := d.prefillCausalEmbeddings(prefix, suffix, projectedFloats(embeddings)); err != nil {
		return nil, err
	}
	return d.sampleAfterEmbeddings(prefix, suffix, pos, generated, sampler, prefillResult{}, opts)
}

func projectedFloats(embeddings *tensor.Tensor) []float32 {
	data := embeddings.Contiguous()
	return data.Storage().F32()[data.Offset():][:data.Numel()]
}

// A causal span uses the same positions and attention mask as text.
// Pack all three ranges together, bounding activation scratch for long clips.
func (d *Decoder) prefillCausalEmbeddings(prefix, suffix []int, rows []float32) error {
	end := len(prefix) + len(rows)/d.d
	total := end + len(suffix)
	for first := 0; first < total; {
		last := first + min(512, total-first)
		dst := d.batchEmbedHost(last - first)
		if first < len(prefix) {
			hi := min(last, len(prefix))
			if err := d.gatherEmbeddings(dst[:(hi-first)*d.d], prefix[first:hi]); err != nil {
				return err
			}
		}
		if lo, hi := max(first, len(prefix)), min(last, end); lo < hi {
			copy(dst[(lo-first)*d.d:], rows[(lo-len(prefix))*d.d:(hi-len(prefix))*d.d])
		}
		if last > end {
			lo := max(first, end)
			if err := d.gatherEmbeddings(dst[(lo-first)*d.d:], suffix[lo-end:last-end]); err != nil {
				return err
			}
		}
		if err := d.runPrefillChunk(nil, first, true, last < total, prefillResult{embeddings: dst}); err != nil {
			return err
		}
		first = last
	}
	return nil
}

// sampleAfterEmbeddings samples up to generated tokens once the embedded prompt is in
// the cache and its last logits are on the device. Sampler history holds the
// text prompt and generated tokens, without projected rows.
func (d *Decoder) sampleAfterEmbeddings(prefix, suffix []int, pos, generated int, sampler nlp.TokenSampler, stage prefillResult, opts []nlp.GenerateOption) ([]int, error) {
	control := generation.Resolve(opts)
	out := make([]int, 0, generated)
	var history []int
	var logits []float32
	var scores []float64
	hostSample := sampler != nil && !fastGreedySampler(sampler)
	if hostSample {
		history = append(append(make([]int, 0, len(prefix)+len(suffix)+generated), prefix...), suffix...)
		logits, scores = make([]float32, d.v), make([]float64, d.v)
	}
	for i := range generated {
		var token int
		if hostSample {
			if err := d.logits.b.DownloadF32(logits); err != nil {
				return nil, err
			}
			for j, logit := range logits {
				scores[j] = float64(logit)
			}
			token = sampler.SampleWithHistory(scores, history)
			if token < 0 || token >= d.v {
				return nil, fmt.Errorf("nlp/gpu: sampler returned invalid token %d", token)
			}
			history = append(history, token)
		} else if argmax, ok := d.logits.b.(deviceArgmaxNer); ok {
			var err error
			token, err = argmax.ArgmaxN(d.v)
			if err != nil {
				return nil, err
			}
		} else {
			logits := make([]float32, d.v)
			if err := d.logits.b.DownloadF32(logits); err != nil {
				return nil, err
			}
			token = sampling.Argmax(logits)
		}
		out = append(out, token)
		if control.Stop(token, sampler) || i+1 == generated {
			break
		}
		if err := d.runPrefillChunk([]int{token}, pos+i, true, false, stage); err != nil {
			return nil, err
		}
	}
	return out, nil
}
