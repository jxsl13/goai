package gpu

import (
	"fmt"
	"image"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func (d *Decoder) recordDenseVisionRotary(r recorder, angles buffer, rows int) error {
	rotary, ok := r.(visionRotaryRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu(%s): image generation requires multi-axis rotary support", d.ops.name)
	}
	if err := rotary.VisionRotary(d.q.b, d.k.b, angles, rows, d.h, d.kvH, d.dk, d.half); err != nil {
		return err
	}
	return recordBarrier(r)
}

// mropeAngles writes interleaved cos/sin pairs for rows whose temporal, height
// and width positions come from at. Each section is a contiguous run of
// frequency pairs (Qwen2-VL M-RoPE, as PaddleOCR-VL uses it); pairs past the
// three sections read the temporal position.
func mropeAngles(dst, frequencies []float32, sections [4]int, divisor float64, at func(row int) [3]int) {
	for row := range len(dst) / (2 * len(frequencies)) {
		coords := at(row)
		for pair, frequency := range frequencies {
			axis := 0
			switch {
			case pair < sections[0]:
			case pair < sections[0]+sections[1]:
				axis = 1
			case pair < sections[0]+sections[1]+sections[2]:
				axis = 2
			}
			sin, cos := math.Sincos(float64(coords[axis]) * float64(frequency) / divisor)
			i := 2 * (row*len(frequencies) + pair)
			dst[i], dst[i+1] = float32(cos), float32(sin)
		}
	}
}

// GeneratePaddleOCRImage replaces one image placeholder with projected image
// rows and generates up to maxNew greedy tokens with a PaddleOCR-VL Metal
// decoder. Prefix and suffix are the tokenized prompt around the placeholder,
// including <|IMAGE_START|> and <|IMAGE_END|>. Pass the rows and tile grid
// from [vision.PaddleOCRProjector.Project].
//
// Image tiles take multimodal rotary positions: the temporal axis stays at the
// first tile's position and the height and width axes add the tile's row and
// column. Text after the image continues from that position plus the larger
// grid side, as in the original model. Decoding is greedy; of opts only the
// stop conditions ([nlp.WithEOS]) apply. The result holds only generated token
// IDs, including the stop token. This method owns the decoder state for the call.
func GeneratePaddleOCRImage(d *Decoder, prefix, suffix []int, projected *tensor.Tensor, grid image.Point, maxNew int, opts ...nlp.GenerateOption) ([]int, error) {
	if d == nil || d.qwen35 != nil || d.eager != nil || d.mla || d.mropeSections == [4]int{} || d.ops.name != string(backend.Metal) ||
		d.metalKVLayout.pages != 0 || d.profiledRotary || d.rotaryDim != d.dk {
		return nil, fmt.Errorf("nlp/gpu: image generation requires a PaddleOCR-VL Metal decoder with multimodal rotary metadata and a contiguous cache")
	}
	if projected == nil || projected.Dtype() != tensor.F32 || projected.Ndim() != 2 ||
		projected.Shape()[1] != d.d || grid.X <= 0 || grid.Y <= 0 || grid.X > d.maxLen/grid.Y {
		return nil, fmt.Errorf("nlp/gpu: invalid PaddleOCR image rows or tile grid")
	}
	tiles := grid.X * grid.Y
	if len(prefix) == 0 || projected.Shape()[0] != tiles || len(prefix) > d.maxLen-tiles || len(suffix) > d.maxLen-tiles-len(prefix) {
		return nil, fmt.Errorf("nlp/gpu: PaddleOCR image prompt needs a prefix and must fit the decoder context")
	}
	for _, text := range [][]int{prefix, suffix} {
		for _, token := range text {
			if token < 0 || token >= d.v {
				return nil, fmt.Errorf("nlp/gpu: invalid token %d in PaddleOCR image prompt", token)
			}
		}
	}
	generated := min(maxNew, d.maxLen-tiles-len(prefix)-len(suffix))
	if generated <= 0 {
		return nil, nil
	}
	// Text before the image reads one position on every axis: plain RoPE.
	if err := d.runPrefill(prefix, 0, true, true, nil); err != nil {
		return nil, err
	}
	start := len(prefix)
	textAngles := func(slot, rows int) []float32 {
		angles := make([]float32, rows*2*d.half)
		shift := max(grid.X, grid.Y) - tiles // rotary position minus cache slot after the image
		mropeAngles(angles, d.invHost, d.mropeSections, float64(d.posDiv), func(row int) [3]int {
			p := slot + row + shift
			return [3]int{p, p, p}
		})
		return angles
	}
	// Dense decoders prefill a whole prompt in one chunk, so the tiles and the
	// text after them each take one.
	data := projected.Contiguous()
	angles := make([]float32, tiles*2*d.half)
	mropeAngles(angles, d.invHost, d.mropeSections, float64(d.posDiv), func(tile int) [3]int {
		return [3]int{start, start + tile/grid.X, start + tile%grid.X}
	})
	tileStage := prefillResult{embeddings: data.Storage().F32()[data.Offset():][:tiles*d.d], visionAngles: angles}
	if err := d.runPrefillChunk(nil, start, true, len(suffix) > 0, tileStage); err != nil {
		return nil, err
	}
	pos := start + tiles
	if len(suffix) > 0 {
		if err := d.runPrefillChunk(suffix, pos, true, false, prefillResult{visionAngles: textAngles(pos, len(suffix))}); err != nil {
			return nil, err
		}
	}
	pos += len(suffix)
	control := generation.Resolve(opts)
	out := make([]int, 0, generated)
	logits := make([]float32, d.v)
	for i := range generated {
		var token int
		if argmax, ok := d.logits.b.(deviceArgmaxNer); ok {
			var err error
			if token, err = argmax.ArgmaxN(d.v); err != nil {
				return nil, err
			}
		} else {
			if err := d.logits.b.DownloadF32(logits); err != nil {
				return nil, err
			}
			token = sampling.Argmax(logits)
		}
		out = append(out, token)
		if control.Stop(token, nil) || i+1 == generated {
			break
		}
		stage := prefillResult{visionAngles: textAngles(pos+i, 1)}
		if err := d.runPrefillChunk([]int{token}, pos+i, true, false, stage); err != nil {
			return nil, err
		}
	}
	return out, nil
}
