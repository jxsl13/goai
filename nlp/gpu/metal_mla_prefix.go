package gpu

import (
	"slices"

	"github.com/jxsl13/goai/internal/generation"
)

// Only the leading valid KV rows still belong to tokens. Keep the original
// prompt length after an overwrite: its length determines its cold tile sizes.
type mlaPromptCache struct {
	tokens     []int
	valid      int
	logits     []float32
	scoreBytes int64 // workspace limit used by the saved pass
}

func (p *mlaPromptCache) truncate(pos int) {
	if p != nil && pos < p.valid {
		p.valid = max(0, pos)
	}
}

func (p *mlaPromptCache) match(d *Decoder, prompt []int, cacheOnly bool) int {
	if p.scoreBytes != d.mlaScoreBytes {
		return 0
	}
	shared := generation.SharedPrefix(prompt, p.tokens[:p.valid])
	if !cacheOnly {
		if len(p.logits) != 0 && shared == len(prompt) && shared == len(p.tokens) {
			return shared
		}
		// A shorter or previously unscored prompt needs its own final row.
		shared = min(shared, len(prompt)-1)
	} else if len(p.logits) != 0 {
		// Only the interior tiles of a scored prompt used cache-only prefill.
		shared = min(shared, len(p.tokens)-1)
	}
	pos := 0
	for pos < shared {
		rows := d.prefillChunkRows(pos, len(prompt)-pos)
		end := pos + rows
		if end > shared || rows != d.prefillChunkRows(pos, len(p.tokens)-pos) {
			break
		}
		pos = end
	}
	return pos
}

// prefillMLAPrefix returns the number of input rows already present in KV.
// Reuse a tile only when its input and shape match the new cold forward.
func (d *Decoder) prefillMLAPrefix(prompt []int, out []float32, cacheOnly bool) (int, error) {
	if err := d.validatePrefill(prompt, 0); err != nil {
		return 0, err
	}
	p := d.mlaPrefix
	pos := p.match(d, prompt, cacheOnly)
	if pos == len(prompt) {
		d.dropPending()
		if cacheOnly {
			return pos, nil
		}
		if err := d.logits.b.UploadF32(p.logits); err == nil {
			copy(out, p.logits)
			return pos, nil
		}
		pos = 0 // Recompute if the cached logits could not be restored.
	}
	budget := d.mlaScoreBytes
	p.valid = 0
	if err := d.runPrefill(prompt[pos:], pos, true, cacheOnly, out); err != nil {
		return 0, err
	}
	// A workspace allocation failure can switch kernels mid-request.
	// Only publish a prefix a fresh run could reproduce from row zero.
	if budget != d.mlaScoreBytes {
		return pos, nil
	}
	p.logits = p.logits[:0]
	if !cacheOnly {
		p.logits = slices.Grow(p.logits, d.v)[:d.v]
		if out != nil {
			copy(p.logits, out)
		} else if err := d.logits.b.DownloadF32(p.logits); err != nil {
			// The requested result is already available to the device sampler.
			return pos, nil
		}
	}
	p.tokens = append(p.tokens[:0], prompt...)
	p.valid = len(prompt)
	p.scoreBytes = budget
	return pos, nil
}
