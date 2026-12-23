package gpu

import (
	"fmt"
	"image"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

type visionRotaryRecorder interface {
	VisionRotary(queries, keys, angles buffer, rows, heads, kvHeads, dim, half int) error
}

func (d *Decoder) recordQwen35Rotary(r recorder, s qwen35Scratch, b block, rows, pos int) error {
	if s.visionAngles == nil {
		return d.recordSeparateRotary(r, b, 0, rows, pos+s.rotaryShift)
	}
	rotary, ok := r.(visionRotaryRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Qwen3.5 image generation requires multi-axis rotary support")
	}
	if err := rotary.VisionRotary(d.q.b, d.k.b, s.visionAngles, rows, d.h, d.kvH, d.dk, d.half); err != nil {
		return err
	}
	return recordBarrier(r)
}

func qwenVisionSections(meta any, half int) [4]int {
	values, ok := meta.([]any)
	if !ok || len(values) != 4 {
		return [4]int{}
	}
	var out [4]int
	var total int
	for i, value := range values {
		var n int
		switch v := value.(type) {
		case uint32:
			n = int(v)
		case int32:
			n = int(v)
		default:
			return [4]int{}
		}
		if n < 0 || n > half {
			return [4]int{}
		}
		out[i] = n
		total += n
	}
	if total != half || out[0] == 0 || out[1] == 0 || out[2] == 0 {
		return [4]int{}
	}
	return out
}

func qwenVisionAngles(dst, frequencies []float32, sections [4]int, grid image.Point, pos, first int, divisor float64) {
	for row := range len(dst) / (2 * len(frequencies)) {
		tile := first + row
		coords := [4]int{pos, pos + tile/grid.X, pos + tile%grid.X, 0}
		for pair, frequency := range frequencies {
			axis := pair % 3
			if pair >= 3*sections[axis] {
				axis = 3
			}
			sin, cos := math.Sincos(float64(coords[axis]) * float64(frequency) / divisor)
			i := 2 * (row*len(frequencies) + pair)
			dst[i], dst[i+1] = float32(cos), float32(sin)
		}
	}
}

// GenerateQwen35Image places the projected tiles between prefix and suffix
// and samples up to maxNew tokens. A nil sampler uses device argmax. Sampler
// history includes the text prompt and generated tokens, excluding image tiles.
func GenerateQwen35Image(d *Decoder, prefix, suffix []int, projected *tensor.Tensor, grid image.Point, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	return generateQwen35Image(d, nil, prefix, suffix, projected, grid, maxNew, sampler, opts...)
}

func generateQwen35Image(d *Decoder, session *ImageSession, prefix, suffix []int, projected *tensor.Tensor, grid image.Point, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	if d == nil || d.qwen35 == nil || d.ops.name != string(backend.Metal) ||
		d.qwen35.visionSections == [4]int{} || d.metalKVLayout.pages != 0 {
		return nil, fmt.Errorf("nlp/gpu: image generation requires a Qwen3.5 Metal decoder with multi-axis rotary metadata and a contiguous cache")
	}
	if projected == nil || projected.Dtype() != tensor.F32 || projected.Ndim() != 2 ||
		projected.Shape()[1] != d.d || grid.X <= 0 || grid.Y <= 0 || grid.X > d.maxLen/grid.Y {
		return nil, fmt.Errorf("nlp/gpu: invalid Qwen3.5 image embeddings or tile grid")
	}
	tiles := grid.X * grid.Y
	if projected.Shape()[0] != tiles || len(prefix) > d.maxLen-tiles || len(suffix) > d.maxLen-tiles-len(prefix) {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 image prompt exceeds the decoder context or has an invalid tile count")
	}
	for _, text := range [][]int{prefix, suffix} {
		for _, token := range text {
			if token < 0 || token >= d.v {
				return nil, fmt.Errorf("nlp/gpu: invalid token %d in Qwen3.5 image prompt", token)
			}
		}
	}
	generated := min(maxNew, d.maxLen-tiles-len(prefix)-len(suffix))
	if generated <= 0 {
		return nil, nil
	}
	err := session.prefill(prefix, suffix, projected, grid, func() error {
		if len(prefix) > 0 {
			if err := d.runPrefill(prefix, 0, true, true, nil); err != nil {
				return err
			}
		}
		x := projectedFloats(projected)
		for first := 0; first < tiles; {
			count := d.qwen35.prefillChunkRows(tiles - first)
			last := first + count
			angles := make([]float32, count*2*d.half)
			qwenVisionAngles(angles, d.invHost, d.qwen35.visionSections, grid, len(prefix), first, float64(d.posDiv))
			result := prefillResult{embeddings: x[first*d.d : last*d.d], visionAngles: angles}
			cacheOnly := last < tiles || len(suffix) > 0
			if err := d.runPrefillChunk(nil, len(prefix)+first, true, cacheOnly, result); err != nil {
				return err
			}
			first = last
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	shift := max(grid.X, grid.Y) - tiles
	pos := len(prefix) + tiles
	stage := prefillResult{rotaryShift: shift}
	for first := 0; first < len(suffix); {
		last := first + d.qwen35.prefillChunkRows(len(suffix)-first)
		if err := d.runPrefillChunk(suffix[first:last], pos+first, true, last < len(suffix), stage); err != nil {
			return nil, err
		}
		first = last
	}
	return d.sampleAfterEmbeddings(prefix, suffix, pos+len(suffix), generated, sampler, stage, opts)
}
