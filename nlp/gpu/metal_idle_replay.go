package gpu

import "slices"

// Use already allocated recurrent storage only when configured slots
// outnumber snapshot buffers. Keep checkpoints and substantially longer histories.
func (s *metalBatchSequence) idleReplaySlot(length int, reserved []metalTokenSpan) int {
	b := s.decoder
	if b.paged == nil || !b.model.canShareHeaderState() || b.mtp != nil || b.lora != nil || len(s.media) != 0 ||
		s.maxSnapshots < 0 || s.slotOnlyCache() || b.slotSimilarity != nil && *b.slotSimilarity == 0 {
		return -1
	}
	if len(b.paged.free)+b.paged.idle.Len() <= len(reserved) && length%metalKVPageTokens != metalKVPageTokens-1 {
		return -1
	}
	size := b.snapshotBytes()
	if size <= 0 || size > metalPrefixCheckpointBytes || int64(b.checkpointBytes)+size <= metalPrefixCheckpointBytes ||
		int64(len(b.slots))*size <= metalPrefixCheckpointBytes || b.canGrowReplays(int(size)) || b.detachedReplay() != nil {
		return -1
	}
	// An aligned prompt can transfer its slot's invalidated private
	// buffer to the page cache without displacing another history.
	if b.replayBudget > 0 && b.prefixes[s.slot].state.b != nil && len(b.prefixes[s.slot].prompt) == 0 {
		return -1
	}
	// Leave room for all idle states under an explicit cache budget.
	if s.cacheBytes > 0 && s.cacheBytes < int64(b.checkpointBytes)+int64(len(b.slots))*size {
		return -1
	}
	// A continuation may have advanced into the next page. Let a
	// comparable scan replace it, while protecting longer histories.
	limit := max(metalBatchTile/2-1, s.length+metalKVPageTokens)
	target, replay := -1, -1
slots:
	for i, seq := range b.slots {
		if seq != nil {
			continue
		}
		p := &b.prefixes[i]
		if p.state.b != nil || len(p.blocks) > 0 || p.parked.length != 0 ||
			len(p.live) > limit || p.used > b.prefixes[s.slot].used {
			continue
		}
		for _, span := range reserved {
			if r := span.replay; r != nil && r.data == nil && r.idleSlot == i {
				continue slots
			}
		}
		// A saved replay can be the only state that resumes a sibling.
		// Prefer a completed continuation even if it ran more recently.
		if p.idleReplay {
			if replay < 0 || p.used < b.prefixes[replay].used {
				replay = i
			}
			continue
		}
		if target < 0 || p.used < b.prefixes[target].used {
			target = i
		}
	}
	if target < 0 {
		return replay
	}
	return target
}

// The scan state is already in target. Share complete KV pages and
// copy the tail now or detach it before the replay becomes writable.
func (b *batchedMetalDecoder) publishIdleReplay(source, target int, prompt []int) bool {
	p := b.paged
	var tail uint32
	if len(prompt)%metalKVPageTokens != 0 {
		src := p.pages[source][len(prompt)/metalKVPageTokens]
		if len(p.free) == 0 && p.idle.Len() == 0 && len(prompt)%metalKVPageTokens == metalKVPageTokens-1 {
			// The source owns the only remaining row. Keep the replay
			// read-only until it can copy the page on admission.
			tail = src
		} else {
			var ok bool
			tail, ok = b.copyBranchPage(src)
			if !ok {
				return false
			}
		}
	}
	p.installPrefix(target, p.pages[source], len(prompt), tail)
	b.prefixEpoch++
	b.prefixes[target] = metalSlotPrefix{live: slices.Clone(prompt), used: b.prefixEpoch, idleReplay: true}
	return true
}

func (s *metalBatchSequence) parkActivePrompt(tokens []int) bool {
	b := s.decoder
	target := s.idleReplaySlot(len(tokens), nil)
	if target < 0 || b.settleFolds() != nil || !b.copyIdleState(s.slot, target, len(tokens)) {
		return false
	}
	if len(tokens)%metalKVPageTokens == 0 {
		b.paged.publishPrefix(s, tokens)
	}
	return b.publishIdleReplay(s.slot, target, tokens)
}
