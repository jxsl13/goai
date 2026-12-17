package gpu

// promptSnapshotBytes is the recurrent state copied for one prompt
// checkpoint. Dense attention reuses the slot's KV without a snapshot.
func (d *Decoder) promptSnapshotBytes() int64 {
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
	p := b.paged
	if p == nil {
		b.trimContiguousPrompts(limit)
		return
	}
	pageBytes := p.layout.pageBytes
	used := func() int64 {
		return int64(len(p.refs)-len(p.free))*pageBytes + int64(b.checkpointBytes)
	}
	// A parked checkpoint occupies an existing slot's state, not an
	// allocated snapshot. Discard these optional hits before evicting KV.
	for i := range b.prefixes {
		if b.prefixes[i].parked.length == 0 {
			continue
		}
		size := b.model.promptSnapshotBytes()
		if size > limit-used() {
			b.dropSlotPrefix(i)
		} else {
			limit -= size
		}
	}
	if used() <= limit {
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
			live += pageBytes
			if entry := p.pageCache[id]; entry != nil {
				live += int64(entry.state.n) * 4
			}
		}
	}
	for used()-live > limit {
		if p.idle.Len() > 0 {
			id := b.evictIdlePage(p.idle.Front())
			p.free = append(p.free, id)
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
	for used > limit {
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
		used -= int64(state.n) * 4
		b.releasePrefixState(state)
	}
}
