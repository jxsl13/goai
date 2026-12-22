package gpu

import "github.com/jxsl13/goai/internal/generation"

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

func (p *mlaPromptCache) match(d *Decoder, prompt []int) int {
	if p.scoreBytes != d.mlaScoreBytes {
		return 0
	}
	shared := generation.SharedPrefix(prompt, p.tokens[:p.valid])
	if shared == len(prompt) && shared == len(p.tokens) {
		return shared
	}

	pos := 0
	for pos < shared {
		rows := d.prefillChunkRows(pos, len(prompt)-pos)
		end := pos + rows
		// A shorter prompt needs its own final vocabulary row.
		if end > shared || end == len(prompt) || rows != d.prefillChunkRows(pos, len(p.tokens)-pos) {
			break
		}
		pos = end
	}
	return pos
}

// prefillMLAPrefix returns the number of input rows already present in KV.
// Reuse a tile only when its input and shape match the new cold forward.
func (d *Decoder) prefillMLAPrefix(prompt []int, out []float32) (int, error) {
	if err := d.validatePrefill(prompt, 0); err != nil {
		return 0, err
	}
	p := d.mlaPrefix
	pos := p.match(d, prompt)
	if pos == len(prompt) {
		d.dropPending()
		if err := d.logits.b.UploadF32(p.logits); err == nil {
			copy(out, p.logits)
			return pos, nil
		}
		pos = 0 // Recompute if the cached logits could not be restored.
	}
	budget := d.mlaScoreBytes
	p.valid = 0
	if err := d.runPrefill(prompt[pos:], pos, true, false, out); err != nil {
		return 0, err
	}
	// A workspace allocation failure can switch kernels mid-request.
	// Only publish a prefix a fresh run could reproduce from row zero.
	if budget != d.mlaScoreBytes {
		return pos, nil
	}
	if p.logits == nil {
		p.logits = make([]float32, d.v)
	}
	if out != nil {
		copy(p.logits, out)
	} else if err := d.logits.b.DownloadF32(p.logits); err != nil {
		// The requested result is already available to the device sampler.
		return pos, nil
	}
	p.tokens = append(p.tokens[:0], prompt...)
	p.valid = len(prompt)
	p.scoreBytes = budget
	return pos, nil
}
