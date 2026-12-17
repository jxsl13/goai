package gpu

import (
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Expose the resident row through the host sampling path. Its buffer
// remains owned by the decoder after sampling.
type residentPromptLogits struct{ gpudecode.BatchLogits }

func (residentPromptLogits) Free() {}

// metalReplayRow borrows the last single-row result. The scheduler owns
// the decoder exclusively and clears this reference before any new work.
type metalReplayRow struct {
	slot int
	buf  buffer
}

func (b *batchIteration) rememberRow(logits gpudecode.BatchLogits) {
	if len(b.ready) != 1 || !b.ready[0].reusePrompt || !b.ready[0].promptRemembered {
		return
	}
	seq, ok := b.ready[0].seq.(*metalBatchSequence)
	if !ok || seq.decoder.mtp != nil {
		return
	}
	d := seq.decoder.model
	row := d.logits.b
	if logits != nil {
		l, ok := logits.(*metalBatchLogits)
		if !ok || l.owner != seq.decoder || l.rows != 1 {
			return
		}
		row = l.buf
	}
	b.lastRow = metalReplayRow{slot: seq.slot, buf: row}
}

// reserveReplay requires an exact live history, including the final input
// token. A failed or cancelled request never publishes that history.
func (b *batchedMetalDecoder) reserveReplay(r *scheduledBatchRequest, last metalReplayRow) *metalBatchSequence {
	if !r.reusePrompt || r.preempted || r.drafts || r.mtp || r.deferredTokens != 0 {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.model
	if d == nil || b.slots[last.slot] != nil || b.prefixes == nil ||
		(last.buf != d.logits.b && last.buf != d.fullLogits.b) {
		return nil
	}
	// Preserve explicit recency-only slot selection.
	if b.slotSimilarity != nil && len(b.slots) > 1 && (*b.slotSimilarity == 0 || *b.slotSimilarity == 1) {
		return nil
	}
	p := &b.prefixes[last.slot]
	if !slices.Equal(p.live, r.history) || p.lora != b.loraKeyFor(r.lora) {
		return nil
	}
	seq := &metalBatchSequence{decoder: b, slot: last.slot, length: len(p.live), lora: slices.Clone(r.lora)}
	p.live = nil
	b.slots[last.slot] = seq
	r.resident = &metalBatchLogits{buf: last.buf, rows: 1, cols: d.v}
	return seq
}
