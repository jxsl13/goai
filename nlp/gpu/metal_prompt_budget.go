package gpu

// promptKVBytes counts the committed rows in a contiguous cache, not
// the unused capacity reserved for the next request.
func (d *Decoder) promptKVBytes(rows int) int64 {
	layers := 0
	for i := range d.blocks {
		if d.blocks[i].kC != nil {
			layers++
		}
	}
	return 2 * int64(layers) * d.kvStorage.bytesFor(int64(rows)*int64(d.kvDim))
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
		size := int64(b.model.qwen35StateFloats()) * 4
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

func (b *batchedMetalDecoder) trimContiguousPrompts(limit int64) {
	var used int64
	for i := range b.prefixes {
		if b.slots[i] == nil {
			p := &b.prefixes[i]
			used += b.model.promptKVBytes(max(len(p.live), len(p.prompt))) + p.snapshotBytes()
		}
	}
	for used > limit {
		oldest := -1
		for i := range b.prefixes {
			p := &b.prefixes[i]
			if b.slots[i] != nil || len(p.live)+len(p.prompt)+len(p.blocks) == 0 && p.state.b == nil {
				continue
			}
			if oldest < 0 || p.used < b.prefixes[oldest].used {
				oldest = i
			}
		}
		if oldest < 0 {
			break
		}
		p := &b.prefixes[oldest]
		used -= b.model.promptKVBytes(max(len(p.live), len(p.prompt))) + p.snapshotBytes()
		b.dropSlotPrefix(oldest)
	}
}
