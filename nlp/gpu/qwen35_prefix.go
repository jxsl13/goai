package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/internal/generation"
)

// Qwen35Checkpoint is the recurrent state at a position in one Decoder's
// live KV cache. It retains the state matrices and active convolution
// windows on the device. Restarting at position zero or restoring an
// earlier checkpoint invalidates checkpoints beyond that position.
// Release the checkpoint when it is no longer needed. Do not copy it
// or use it concurrently with its decoder.
type Qwen35Checkpoint struct {
	owner          *Decoder
	position       int
	data           buffer
	hasLogits      bool
	hasDraftHidden bool
}

// Position returns the number of tokens consumed when the checkpoint was taken.
func (c *Qwen35Checkpoint) Position() int { return c.position }

// Release frees the checkpoint. Releasing it more than once is safe.
func (c *Qwen35Checkpoint) Release() {
	if c == nil || c.owner == nil {
		return
	}
	checkpoints := c.owner.qwen35.checkpoints
	if _, ok := checkpoints[c]; !ok {
		return
	}
	delete(checkpoints, c)
	if c.data != nil {
		c.data.Release()
	}
	c.owner, c.data = nil, nil
}

func (s *qwen35Decoder) discardCheckpointsAfter(pos int) {
	for checkpoint := range s.checkpoints {
		if checkpoint.position > pos {
			checkpoint.Release()
		}
	}
}

// CheckpointQwen35 saves a Qwen3.5 decoder's current recurrent state.
// Keep the decoder and its mapped GGUF open for the checkpoint's lifetime.
func (d *Decoder) CheckpointQwen35() (*Qwen35Checkpoint, error) {
	return d.checkpointQwen35(false, nil)
}

func (d *Decoder) checkpointQwen35(withLogits bool, hidden buffer) (*Qwen35Checkpoint, error) {
	s := d.qwen35
	if s == nil || s.nextPos <= 0 {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 checkpoint requires committed recurrent state")
	}
	floats := d.qwen35StateFloats()
	if withLogits {
		floats += d.v
	}
	if hidden != nil {
		floats += d.d
	}
	c := &Qwen35Checkpoint{owner: d, position: s.nextPos, hasLogits: withLogits, hasDraftHidden: hidden != nil}
	if floats > 0 {
		data, err := d.ops.scratchBuffer(floats)
		if err != nil {
			return nil, err
		}
		c.data = data
		if err := d.copyQwen35StateAndHidden(c.data, hidden, 0, c.position%2, c.hasLogits, false); err != nil {
			data.Release()
			return nil, err
		}
	}
	if s.checkpoints == nil {
		s.checkpoints = make(map[*Qwen35Checkpoint]struct{})
	}
	s.checkpoints[c] = struct{}{}
	return c, nil
}

// RestoreQwen35 restores a live checkpoint from this decoder. The next
// Step or StepN must begin at its Position. Newer checkpoints are released
// because subsequent appends can overwrite their cached keys and values.
func (d *Decoder) RestoreQwen35(c *Qwen35Checkpoint) error {
	if d.qwen35 == nil || c == nil || c.owner != d {
		return fmt.Errorf("nlp/gpu: Qwen3.5 checkpoint is invalid for this decoder")
	}
	if _, ok := d.qwen35.checkpoints[c]; !ok {
		return fmt.Errorf("nlp/gpu: Qwen3.5 checkpoint is no longer live")
	}
	d.dropPending()
	if p := d.qwen35.prefix; p != nil {
		p.liveScores = nil
	}
	// A failed copy can leave the decoder state partly restored.
	d.qwen35.nextPos = -1
	var hidden buffer
	if c.hasDraftHidden {
		hidden = d.qwen35.mtp.hidden.b
	}
	if err := d.copyQwen35StateAndHidden(c.data, hidden, 0, c.position%2, c.hasLogits, true); err != nil {
		return err
	}
	d.qwen35.nextPos = c.position
	d.qwen35.discardCheckpointsAfter(c.position)
	return nil
}

func (s *qwen35Decoder) checkpointSizes() (state, history int) {
	return s.valueHeads * 128 * 128, (s.taps - 1) * (2*s.keyHeads + s.valueHeads) * 128
}

func (d *Decoder) qwen35StateFloats() int {
	return d.deltaStateFloats() + d.qwen35.qwen4.stateFloats()
}

func (d *Decoder) deltaStateFloats() int {
	state, history := d.qwen35.checkpointSizes()
	floats := 0
	for _, layer := range d.blocks {
		if layer.dnet != nil {
			floats += state + history
		}
	}
	return floats
}

func (d *Decoder) copyQwen35State(data buffer, slot, historyIndex int, withLogits, restore bool) error {
	return d.copyQwen35StateAndHidden(data, nil, slot, historyIndex, withLogits, restore)
}

// The draft pairs the next embedding with the preceding target residual.
// Keep that boundary row at the front of an MTP checkpoint.
func (d *Decoder) copyQwen35StateAndHidden(data, hidden buffer, slot, historyIndex int, withLogits, restore bool) error {
	if data == nil {
		return nil
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	offset := 0
	if hidden != nil {
		src, dst := hidden, data
		if restore {
			src, dst = data, hidden
		}
		if err := r.Blit(src, 0, dst, 0, d.d); err != nil {
			return err
		}
		offset = d.d
	}
	if err := d.recordQwen35StateCopy(r, data, offset, slot, historyIndex, withLogits, restore); err != nil {
		return err
	}
	return r.Finish()
}

func (d *Decoder) recordQwen35StateCopy(r recorder, data buffer, offset, slot, historyIndex int, withLogits, restore bool) error {
	move := func(b buffer, n int) error {
		if n == 0 {
			return nil
		}
		start := offset
		offset += n
		if restore {
			return r.Blit(data, start, b, slot*n, n)
		}
		return r.Blit(b, slot*n, data, start, n)
	}
	state, history := d.qwen35.checkpointSizes()
	for _, b := range d.blocks {
		if b.dnet == nil {
			continue
		}
		if err := move(b.dnet.state, state); err != nil {
			return err
		}
		if err := move(b.dnet.history[historyIndex], history); err != nil {
			return err
		}
	}
	if err := d.qwen35.qwen4.moveState(move); err != nil {
		return err
	}
	if withLogits {
		if err := move(d.logits.b, d.v); err != nil {
			return err
		}
	}
	return nil
}

type qwen35PrefixCache struct {
	// liveScores identifies a scored checkpoint whose state and vocabulary
	// row are both still installed. A position alone cannot identify logits.
	liveScores   *Qwen35Checkpoint
	capacity     int
	extended     bool // previous prefill extended the previous prompt
	previousFork int  // shared boundary observed on the previous prefill
	tokens       []int
	boundaries   []int
	entries      []*Qwen35Checkpoint // least recently used first
}

// Scoring and KV-only restarts invalidate caller-owned checkpoints. Use
// the ordinary forward for that restart, even if the cached prompt matches.
func (s *qwen35Decoder) canReusePrefixOnRestart() bool {
	if s.prefix == nil {
		return false
	}
	live := 0
	for _, c := range s.prefix.entries {
		if c.owner != nil {
			live++
		}
	}
	return live == len(s.checkpoints)
}

func (p *qwen35PrefixCache) clear() {
	p.liveScores = nil
	for _, c := range p.entries {
		c.Release()
	}
	p.tokens, p.boundaries, p.entries = nil, nil, nil
	p.previousFork = 0
	p.extended = false
}

func (p *qwen35PrefixCache) match(prompt, boundaries []int, shared int, mtp *qwen35MetalMTP, cacheOnly bool) (*Qwen35Checkpoint, int) {
	// The cold path must use the same chunk shapes up to the checkpoint.
	// A different shape can choose different prefill or decode kernels.
	limit := 0
	for i, end := range boundaries {
		if end > shared || i >= len(p.boundaries) || end != p.boundaries[i] {
			break
		}
		limit = end
	}
	// MTP captures every target residual for the draft. The saved
	// boundary row and logits must come from the same prefill path.
	var best *Qwen35Checkpoint
	for _, c := range p.entries {
		if c.owner == nil || c.hasDraftHidden != (mtp != nil) || c.position > limit {
			continue
		}
		// The last tile of a scored prompt can use the single-row decode
		// path. Reuse an unscored state for a KV-only prefill.
		if cacheOnly && c.hasLogits || !cacheOnly && c.position == len(prompt) && !c.hasLogits {
			continue
		}
		if best == nil || c.position > best.position {
			best = c
		}
	}
	// A genuine fork predicts a useful checkpoint for later sibling
	// requests.
	if p.capacity > 1 && shared < min(len(prompt), len(p.tokens)) {
		return best, limit
	}
	return best, 0
}

func (d *Decoder) prefillQwen35(prompt []int, logits []float32, mtp *qwen35MetalMTP, cacheOnly bool) (reused int, err error) {
	if err := d.validatePrefill(prompt, 0); err != nil {
		return 0, err
	}
	s := d.qwen35
	p := s.prefix
	live := p.liveScores
	p.liveScores = nil
	defer func() {
		if err != nil {
			p.clear()
		}
	}()
	var boundaries []int
	full := 0
	for pos := 0; pos < len(prompt); {
		rows := s.prefillChunkRows(len(prompt) - pos)
		// Once a short chunk is used, later boundaries depend on the
		// terminal shape. A longer cold prompt can use different chunks.
		if pos == full && rows == s.prefillRows {
			full += rows
		}
		pos += rows
		boundaries = append(boundaries, pos)
	}
	shared := generation.SharedPrefix(p.tokens, prompt)
	extends := shared > 0 && shared == len(p.tokens) && shared < len(prompt)
	hit, fork := p.match(prompt, boundaries, shared, mtp, cacheOnly)
	keep := fork
	switch {
	case extends && (hit == nil || hit.position <= full):
		// Retain the newest full-width boundary we can still capture.
		keep = full
	case p.capacity == 1 && p.extended && hit != nil && shared == len(prompt) && shared == len(p.tokens):
		// An extension and its first repeat can share one checkpoint.
		// A second repeat keeps the prompt tip for subsequent requests.
		keep = hit.position
	case hit != nil && hit.position == p.previousFork && fork > hit.position:
		// Give the shared ancestor one more request before replacing it.
		keep = hit.position
	}
	if hit != nil {
		if hit == live && hit.position == len(prompt) && s.nextPos == hit.position {
			// match already checked tokens, physical chunk boundaries and
			// scoring mode. Keep the resident state and read the row below.
			d.dropPending()
		} else if err := d.RestoreQwen35(hit); err != nil {
			return 0, err
		}
		reused = hit.position
		p.entries = slices.DeleteFunc(p.entries, func(c *Qwen35Checkpoint) bool { return c.owner == nil || c == hit })
		p.entries = append(p.entries, hit)
		if reused == len(prompt) {
			p.tokens = p.tokens[:reused]
			p.boundaries = boundaries
			p.extended = false
			if logits != nil {
				return reused, d.logits.b.DownloadF32(logits)
			}
			return reused, nil
		}
	} else {
		p.clear()
	}
	pos := reused
	for i, end := range boundaries {
		if end <= pos {
			continue
		}
		scoreLast := end == len(prompt) && !cacheOnly
		var out []float32
		if scoreLast {
			out = logits
		}
		if err := d.runQwen35PromptChunk(prompt[pos:end], pos, scoreLast, out, mtp); err != nil {
			return reused, err
		}
		pos = end
		slots := p.capacity
		if keep > 0 && end > keep {
			slots-- // the earlier checkpoint still occupies a slot
		}
		if end != keep && len(boundaries)-i > slots {
			continue
		}
		if len(p.entries) == p.capacity {
			oldest := 0
			if p.entries[oldest].position == keep {
				oldest++
			}
			p.entries[oldest].Release()
			p.entries = slices.Delete(p.entries, oldest, oldest+1)
		}
		var hidden buffer
		if mtp != nil {
			hidden = mtp.hidden.b
		}
		c, err := d.checkpointQwen35(scoreLast, hidden)
		if err != nil {
			return reused, err
		}
		p.entries = append(p.entries, c)
	}
	p.tokens = append(p.tokens[:0], prompt...)
	p.boundaries = boundaries
	p.previousFork = fork
	p.extended = extends
	return reused, nil
}
