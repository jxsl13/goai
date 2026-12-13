package gpu

import (
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

// Keep hybrid checkpoints bounded independently of the already reserved KV.
const metalPrefixCheckpointBytes = 256 << 20

type metalSlotPrefix struct {
	live, prompt []int
	state        growBuffer
	used         uint64
}

func (b *batchedMetalDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || len(prompt) == 0 {
		return nil
	}
	if b.prefixes == nil {
		b.prefixes = make([]metalSlotPrefix, len(b.slots))
	}
	// The final prompt token always runs again to produce fresh logits.
	prefix := prompt[:len(prompt)-1]
	slot, length, restore := -1, 0, false
	for i, seq := range b.slots {
		if seq != nil {
			continue
		}
		p := &b.prefixes[i]
		n := generation.SharedPrefix(prefix, p.live)
		fromCheckpoint := false
		if b.model.qwen35 != nil {
			if n < len(p.live) {
				n = 0 // The live recurrent state cannot be rewound.
			}
			if len(p.prompt) > n && generation.SharedPrefix(prefix, p.prompt) == len(p.prompt) {
				n, fromCheckpoint = len(p.prompt), true
			}
		}
		if slot < 0 || n > length || n == length && p.used < b.prefixes[slot].used {
			slot, length, restore = i, n, fromCheckpoint
		}
	}
	if slot < 0 {
		return nil
	}
	p := &b.prefixes[slot]
	if restore && b.model.copyQwen35State(p.state.b, slot, 0, false, true) != nil {
		length = 0
	}
	p.live = nil
	if length < len(p.prompt) {
		p.prompt = nil
	}
	b.prefixEpoch++
	p.used = b.prefixEpoch
	seq := &metalBatchSequence{decoder: b, slot: slot, length: length}
	b.slots[slot] = seq
	return seq
}

func (s *metalBatchSequence) RememberPrompt(tokens []int) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.slots[s.slot] != s || b.model.qwen35 == nil || b.prefixes == nil || len(tokens) == 0 || len(tokens) != s.length {
		return
	}
	p := &b.prefixes[s.slot]
	if slices.Equal(p.prompt, tokens) {
		return
	}
	p.prompt = nil
	d := b.model
	state, history := d.qwen35.checkpointSizes()
	floats := 0
	for _, layer := range d.blocks {
		if layer.dnet != nil {
			floats += state + history
		}
	}
	if floats > metalPrefixCheckpointBytes/4 {
		return
	}
	if p.state.b == nil {
		for b.checkpointBytes+floats*4 > metalPrefixCheckpointBytes {
			oldest := -1
			for i := range b.prefixes {
				entry := &b.prefixes[i]
				if entry.state.b != nil && (oldest < 0 || entry.used < b.prefixes[oldest].used) {
					oldest = i
				}
			}
			b.releaseSlotCheckpoint(oldest)
		}
		if _, err := p.state.ensure(d.ops.newBuffer, floats); err != nil {
			return // Prompt reuse is optional for the request.
		}
		b.checkpointBytes += p.state.n * 4
	}
	if d.copyQwen35State(p.state.b, s.slot, 0, false, false) == nil {
		p.prompt = slices.Clone(tokens)
	}
}

func (s *metalBatchSequence) RememberConsumed(tokens []int) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.prefixes != nil && b.slots[s.slot] == s && len(tokens) == s.length {
		b.prefixes[s.slot].live = slices.Clone(tokens)
	}
}

func (b *batchedMetalDecoder) dropSlotPrefix(slot int) {
	if b.prefixes == nil {
		return
	}
	b.releaseSlotCheckpoint(slot)
	b.prefixes[slot] = metalSlotPrefix{}
}

func (b *batchedMetalDecoder) releaseSlotCheckpoint(slot int) {
	p := &b.prefixes[slot]
	b.checkpointBytes -= p.state.n * 4
	p.state.release()
	p.prompt = nil
}
