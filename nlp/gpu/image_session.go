package gpu

import (
	"fmt"
	"image"
	"slices"
	"weak"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// ImageSession reuses the text and image prefix of the last image request.
// Give the session exclusive use of a contiguous Gemma 3 or Qwen3.5 Metal
// decoder. Keep projected tensors immutable while using the session.
// Do not copy the session or use it concurrently.
type ImageSession struct {
	decoder    *Decoder
	prefix     []int
	rows       weak.Pointer[tensor.Tensor]
	grid       image.Point
	checkpoint *Qwen35Checkpoint
}

// NewImageSession starts an empty image session. Releasing the decoder also
// releases any Qwen3.5 checkpoint retained by the session.
func NewImageSession(d *Decoder) *ImageSession { return &ImageSession{decoder: d} }

// Generate samples a reply from prefix, image rows and suffix. Use a zero
// grid for Gemma 3 and the projector's tile grid for Qwen3.5. Requests
// with the same prefix tokens, tensor and grid can reuse live decoder KV.
func (s *ImageSession) Generate(prefix, suffix []int, rows *tensor.Tensor, grid image.Point, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	d := s.decoder
	if d == nil {
		return nil, fmt.Errorf("nlp/gpu: image session requires a decoder")
	}
	var out []int
	var err error
	if d.qwen35 != nil {
		out, err = generateQwen35Image(d, s, prefix, suffix, rows, grid, maxNew, sampler, opts...)
	} else {
		if grid != (image.Point{}) {
			return nil, fmt.Errorf("nlp/gpu: Gemma 3 requires a fixed image grid")
		}
		out, err = generateGemma3Image(d, s, prefix, suffix, rows, maxNew, sampler, opts...)
	}
	if err != nil {
		s.clear()
	}
	return out, err
}

func (s *ImageSession) clear() {
	s.checkpoint.Release()
	s.checkpoint = nil
	s.rows = weak.Pointer[tensor.Tensor]{}
	s.prefix = nil
}

// The last image logits have been overwritten by generation. An empty
// suffix needs those logits and must take the ordinary prefill path.
func (s *ImageSession) prefill(prefix, suffix []int, rows *tensor.Tensor, grid image.Point, run func() error) error {
	if s == nil {
		return run()
	}
	if len(suffix) > 0 && s.rows.Value() == rows && s.grid == grid && slices.Equal(s.prefix, prefix) {
		if s.checkpoint != nil {
			return s.decoder.RestoreQwen35(s.checkpoint)
		}
		return nil
	}
	s.clear()
	if err := run(); err != nil {
		return err
	}
	if len(suffix) == 0 {
		return nil
	}
	if s.decoder.qwen35 != nil {
		checkpoint, err := s.decoder.CheckpointQwen35()
		if err != nil {
			return err
		}
		s.checkpoint = checkpoint
	}
	s.prefix = slices.Clone(prefix)
	s.rows = weak.Make(rows)
	s.grid = grid
	return nil
}
