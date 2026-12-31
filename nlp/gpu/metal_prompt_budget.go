package gpu

// promptSnapshotBytes is the recurrent state copied for one prompt
// checkpoint. Dense attention reuses the slot's KV without a snapshot.
func (d *Decoder) promptSnapshotBytes() int64 {
	if d.nemotronH != nil {
		return d.nemotronH.snapshotBytes
	}
	if d.qwen35 == nil {
		return 0
	}
	return int64(d.qwen35StateFloats()) * 4
}

func (p *metalSlotPrefix) snapshotBytes() int64 {
	n := p.state.n
	for _, block := range p.blocks {
		n += block.state.n
	}
	return int64(n) * 4
}

// trimPromptCache runs under the decoder lock when a slot is released.
// Return evicted storage to the live pool without resizing its slabs.
func (b *batchedMetalDecoder) trimPromptCache(limit int64) {
	if b.paged == nil {
		b.trimContiguousPrompts(limit)
		return
	}
	b.trimPagedPrompts(limit, false)
}

func (b *batchedMetalDecoder) trimPagedPrompts(limit int64, keepSlotKV bool) {
	p := b.paged
	pageBytes := p.layout.pageBytes
	used := func() int64 {
		pages := len(p.refs) - len(p.free)
		if keepSlotKV {
			pages = p.idle.Len()
		}
		return int64(pages)*pageBytes + int64(b.checkpointBytes)
	}
	// Parked checkpoints occupy idle slots, outside checkpointBytes.
	// Avoid scanning live pages unless the combined total exceeds the limit.
	parked := 0
	for i := range b.prefixes {
		if b.prefixes[i].parked.length != 0 {
			parked++
		}
	}
	var stateBytes int64
	if parked > 0 {
		stateBytes = b.model.promptSnapshotBytes()
	}
	if int64(parked)*stateBytes <= limit-used() {
		return
	}
	// A page shared by several slots is charged once. Any live reference
	// protects it and its checkpoint until the last such slot finishes.
	seen := p.seenPages()
	var live int64
	for i, seq := range b.slots {
		if seq == nil {
			continue
		}
		live += int64(seq.shiftState.state.n) * 4
		if b.prefixes != nil {
			live += b.prefixes[i].snapshotBytes()
		}
		for _, id := range p.pages[i] {
			if seen[id] {
				continue
			}
			seen[id] = true
			if !keepSlotKV {
				live += pageBytes
			}
			if entry := p.pageCache[id]; entry != nil {
				live += int64(entry.state.n) * 4
			}
		}
	}
	// Discard optional parked states before evicting idle KV. The pages
	// still in use by a running request must not count against either.
	if parked > 0 {
		idle := used() - live
		for i := range b.prefixes {
			if b.prefixes[i].parked.length == 0 {
				continue
			}
			if stateBytes > limit-idle {
				b.dropSlotPrefix(i)
			} else {
				limit -= stateBytes
			}
		}
	}
	for used()-live > limit {
		if p.idle.Len() > 0 {
			id := b.evictIdlePage(p.idle.Front())
			p.free = append(p.free, id)
		} else if keepSlotKV {
			// Only snapshots remain chargeable. Never drop slot KV to
			// free a checkpoint, or remove a state backing a live page.
			b.trimPrivateSnapshots(used() - live - limit)
			for e := p.states.Front(); e != nil && used()-live > limit; {
				entry := e.Value.(*metalCachedPage)
				e = e.Next()
				if !seen[entry.page] {
					b.spillCheckpoint(entry, false)
					b.releasePrefixState(p.takeCheckpoint(entry))
				}
			}
			break
		} else if !b.reclaimIdlePagedSlot() {
			break
		}
	}
}

// A fixed slot owns its KV and live recurrent state for the lifetime of
// the decoder. Only extra snapshots can return memory to the allocator.
func (b *batchedMetalDecoder) trimContiguousPrompts(limit int64) {
	if limit == 0 {
		for i := range b.prefixes {
			if b.slots[i] == nil {
				b.dropSlotPrefix(i)
			}
		}
		return
	}
	if int64(b.checkpointBytes) <= limit {
		return
	}
	var used int64
	for i := range b.prefixes {
		if b.slots[i] == nil {
			used += b.prefixes[i].snapshotBytes()
		}
	}
	b.trimPrivateSnapshots(used - limit)
}

func (b *batchedMetalDecoder) trimPrivateSnapshots(excess int64) {
	for excess > 0 {
		var oldest *metalSlotPrefix
		for i := range b.prefixes {
			p := &b.prefixes[i]
			if b.slots[i] != nil || (p.state.b == nil && len(p.blocks) == 0) {
				continue
			}
			if oldest == nil || p.used < oldest.used {
				oldest = p
			}
		}
		if oldest == nil {
			break
		}
		state := oldest.takePrivateState()
		excess -= int64(state.n) * 4
		b.releasePrefixState(state)
	}
}

// Free pages in an allocated slab already consume memory. Only future
// slabs can back additional replay buffers.
func (b *batchedMetalDecoder) replayLimit(committed int) int {
	if !b.shareReplayKV {
		return b.replayBudget
	}
	layout := b.paged.layout
	uncommitted := int64(layout.pages-committed) * layout.pageBytes
	return metalPrefixCheckpointBytes + int(min(int64(b.replayBudget-metalPrefixCheckpointBytes), uncommitted))
}

// Called under the decoder lock before committing another KV slab.
// Snapshots are optional copies. Keep live KV, scans and shift states.
func (b *batchedMetalDecoder) reclaimReplayBytes(limit int) bool {
	if b.checkpointBytes <= limit {
		return true
	}
	// Return optional midpoints before sacrificing exact replays.
	if b.replayDepth >= 3 {
		for e := b.paged.states.Front(); e != nil && b.checkpointBytes > limit; {
			entry := e.Value.(*metalCachedPage)
			e = e.Next()
			if entry.kind == midpointCheckpoint && !entry.queued {
				b.spillCheckpoint(entry, false)
				b.releasePrefixState(b.paged.takeCheckpoint(entry))
			}
		}
	}
	b.trimPrivateSnapshots(int64(b.checkpointBytes - limit))
	for b.checkpointBytes > limit && b.paged.states.Len() > 0 {
		entry := b.paged.oldestCheckpoint(-1)
		b.spillCheckpoint(entry, false)
		b.releasePrefixState(b.paged.takeCheckpoint(entry))
	}
	for i := range b.prefixes {
		if b.checkpointBytes <= limit {
			break
		}
		if p := &b.prefixes[i]; p.state.b != nil {
			b.releasePrefixState(p.takePrivateState())
		}
	}
	return b.checkpointBytes <= limit
}
