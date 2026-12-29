package gpu

// oldestCheckpoint returns the least recently used checkpoint of a slot, or
// of every slot for -1. Shared checkpoints stay while they take at most half
// of the places: a long conversation passes over the end of its system
// prompt without a use that would show its value to the next one.
func (p *metalPagedKV) oldestCheckpoint(slot int) *metalCachedPage {
	var oldest, oldestShared *metalCachedPage
	total, shared := 0, 0
	for e := p.states.Front(); e != nil; e = e.Next() {
		entry := e.Value.(*metalCachedPage)
		if slot >= 0 && entry.owner != slot {
			continue
		}
		total++
		if entry.kind == sharedCheckpoint {
			shared++
			if oldestShared == nil {
				oldestShared = entry
			}
		} else if oldest == nil {
			oldest = entry
		}
	}
	if 2*shared > total {
		return oldestShared
	}
	return oldest
}

// A queued sibling may already depend on a branch point.
func (entry *metalCachedPage) recyclableShort() bool {
	return entry.short && !entry.queued && entry.kind != sharedCheckpoint
}

// A short prefix is cheap to recompute. Even after a hit, prefer
// recycling it over displacing a longer conversation or private replay.
func (p *metalPagedKV) shortCheckpoint(slot int) *metalCachedPage {
	for e := p.states.Front(); e != nil; e = e.Next() {
		entry := e.Value.(*metalCachedPage)
		if entry.recyclableShort() && (slot < 0 || entry.owner == slot) {
			return entry
		}
	}
	return nil
}

// A multi-slot server can fill its entire snapshot pool with
// private replay states. Keep live requests out of this search.
func (b *batchedMetalDecoder) idleShortPrompt() int {
	oldest := -1
	for i := range min(len(b.prefixes), len(b.slots)) {
		p := &b.prefixes[i]
		if b.slots[i] == nil && p.state.b != nil && len(p.prompt) < metalBatchTile/2 &&
			(oldest < 0 || p.used < b.prefixes[oldest].used) {
			oldest = i
		}
	}
	return oldest
}

func (b *batchedMetalDecoder) preferShortCheckpoints() bool {
	return b.paged != nil && b.mtp == nil && b.lora == nil && b.model.canShareHeaderState()
}

// Only use spare capacity or another short snapshot. Check before
// publishing pages so a declined snapshot costs no KV or state copy.
func (s *metalBatchSequence) canSaveShortCheckpoint() bool {
	b := s.decoder
	size := b.snapshotBytes()
	if s.cacheBytes > 0 && int64(b.checkpointBytes)+size > s.cacheBytes {
		return false
	}
	if int64(b.checkpointBytes)+size > metalPrefixCheckpointBytes && b.paged.shortCheckpoint(-1) == nil && b.idleShortPrompt() < 0 {
		return false
	}
	if s.maxSnapshots == 0 {
		return true
	}
	used := 0
	if b.prefixes[s.slot].state.b != nil {
		used++
	}
	for e := b.paged.states.Front(); e != nil; e = e.Next() {
		entry := e.Value.(*metalCachedPage)
		if entry.owner == s.slot {
			if entry.recyclableShort() {
				return true
			}
			used++
		}
	}
	return used < s.maxSnapshots
}

// Keep an active request's snapshot when a shorter prompt
// checkpoint no longer has any slot referencing its KV page.
func (p *metalPagedKV) idlePromptBefore(rows int) *metalCachedPage {
	if rows <= metalBatchTile/2 {
		return nil
	}
	for e := p.states.Front(); e != nil; e = e.Next() {
		entry := e.Value.(*metalCachedPage)
		if entry.idle == nil || entry.kind != promptCheckpoint || entry.queued {
			continue
		}
		if n := p.sharedHeaderRows(entry); n > 0 && n < rows {
			return entry
		}
	}
	return nil
}

// Prefer detached pages. Otherwise take an older intermediate state
// from a slot with multiple stops, leaving its most recent stop intact.
// Walk newest to oldest so the last eligible victim is the least recent.
func (b *batchedMetalDecoder) replayVictim() *metalCachedPage {
	if b.replayDepth < 2 {
		return nil
	}
	var seen uint16 // dense replay plans support at most 16 slots
	var detached, redundant *metalCachedPage
	for e := b.paged.states.Back(); e != nil; e = e.Prev() {
		entry := e.Value.(*metalCachedPage)
		if entry.queued || entry.kind == sharedCheckpoint {
			continue
		}
		if entry.idle != nil {
			detached = entry
			continue
		}
		if entry.kind >= branchCheckpoint {
			continue
		}
		bit := uint16(1) << entry.owner
		// A protected midpoint covers earlier stops even before
		// this prompt has reached its tail.
		if entry.kind != midpointCheckpoint && seen&bit != 0 {
			redundant = entry
		}
		seen |= bit
	}
	if detached != nil {
		return detached
	}
	return redundant
}
