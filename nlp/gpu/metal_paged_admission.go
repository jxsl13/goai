package gpu

import "github.com/jxsl13/goai/internal/generation"

// canAdmitKV accounts for pending prompt pages and the next decode position
// of every resident request before another prompt takes a slot. Fall back to
// physical prefix accounting only when the cheap logical bound exceeds the
// pool, since shared pages can make those requests fit.
func (b *batchedMetalDecoder) canAdmitKV(running []pagedKVReservation, prompt []int, reuse bool, scales []float32) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	p := b.paged
	if p == nil {
		return true
	}
	capacity := p.layout.pages
	needed := metalKVPages(len(prompt))
	for _, request := range running {
		s := request.seq.(*metalBatchSequence)
		needed += max(metalKVPages(request.tokens), len(p.pages[s.slot]))
	}
	if needed <= len(p.refs) {
		return true
	}
	if p.pressured() {
		capacity = len(p.refs)
	}
	if needed <= capacity {
		return true
	}
	// IDs are dense and bounded by committed pages, even when the pool
	// can grow further. Reuse this scratch across admission attempts.
	seen := p.seenPages()
	for _, request := range running {
		s := request.seq.(*metalBatchSequence)
		for _, id := range p.pages[s.slot] {
			if seen[id] {
				needed--
			}
			seen[id] = true
		}
	}
	// A pending follower still reserves its entire prompt until the
	// fork commits. Count its unallocated shared pages only once, using
	// earlier leaders so that peers cannot both claim the same saving.
	for i, request := range running {
		if needed <= capacity {
			return true
		}
		if i == 0 || len(request.prefix) == 0 {
			continue
		}
		seq := request.seq.(*metalBatchSequence)
		attached := len(p.pages[seq.slot])
		if len(request.prefix)/metalKVPageTokens > attached {
			shared := b.liveForkPages(running[:i], request.prefix, seq.loraKey(), seq.length)
			needed -= max(0, shared-attached)
		}
	}
	if reuse && len(prompt) > 0 && needed > capacity {
		prefix := prompt[:len(prompt)-1]
		key := b.loraKeyFor(scales)
		shared, _ := p.matchPrefix(prefix, b.model.qwen35 != nil, key)
		if b.model.qwen35 != nil && b.mtp == nil && len(p.matched) > len(shared) {
			shared = b.admitParkedPrefix(prompt, key, shared)
		}
		for _, id := range shared {
			if seen[id] {
				needed--
			}
		}
		// Avoid scanning running histories when even a complete fork
		// of the remaining prefix cannot fit the private sampling row.
		if needed > capacity && needed-capacity <= len(prefix)/metalKVPageTokens-len(shared) {
			needed -= b.pendingForkPages(running, prefix, key, len(shared))
		}
	}
	return needed <= capacity
}

// A parked hit attaches the canonical pages, even if they have no
// separate state buffer. A competing private match can use different
// page IDs, so do not claim the extra saving when one can win.
func (b *batchedMetalDecoder) admitParkedPrefix(prompt []int, key string, shared []uint32) []uint32 {
	prefix := prompt[:len(prompt)-1]
	preferred, _ := b.preferredPromptSlot(prompt, len(prefix), key)
	best := len(shared) * metalKVPageTokens
	for i, slot := range b.prefixes {
		if preferred >= 0 && preferred != i {
			continue
		}
		if b.slots[i] == nil && slot.lora == key && slot.parked.length > best && b.paged.matchesParked(slot.parked) {
			best = slot.parked.length
		}
	}
	if best == len(shared)*metalKVPageTokens {
		return shared
	}
	for i, slot := range b.prefixes {
		// With a preferred parked source, no other idle slot can win.
		// A live peer may still supply a longer private checkpoint.
		if slot.lora != key || (preferred >= 0 && b.slots[i] == nil) {
			continue
		}
		if len(slot.prompt) >= best && generation.SharedPrefix(prefix, slot.prompt) >= best ||
			b.slots[i] == nil && len(slot.live) >= best && generation.SharedPrefix(prefix, slot.live) >= best {
			return shared
		}
	}
	return b.paged.matched[:best/metalKVPageTokens]
}

// liveForkPages finds the longest prefix a single leader can provide.
// Match the scheduler's position ordering and recurrent state constraints.
func (b *batchedMetalDecoder) liveForkPages(leaders []pagedKVReservation, prefix []int, key string, pos int) int {
	best := 0
	for _, request := range leaders {
		if len(request.prefix) <= best {
			continue
		}
		seq := request.seq.(*metalBatchSequence)
		if seq.length < pos {
			continue
		}
		common := sharedPromptTokens(prefix, request.prefix)
		if common <= best || seq.loraKey() != key {
			continue
		}
		// A recurrent state cannot be forked from beyond the boundary.
		if b.model.qwen35 != nil && seq.length > common {
			continue
		}
		best = common
		if best == len(prefix)/metalKVPageTokens*metalKVPageTokens {
			break
		}
	}
	return best / metalKVPageTokens
}

// Charge pages the candidate can already attach until the live fork
// replaces them, even if they belong to an idle private slot.
func (b *batchedMetalDecoder) pendingForkPages(running []pagedKVReservation, prefix []int, key string, attached int) int {
	best := b.liveForkPages(running, prefix, key, 0)
	if best <= attached {
		return 0
	}
	for i, slot := range b.prefixes {
		if b.slots[i] != nil || slot.lora != key {
			continue
		}
		// A private slot can restore more than the published page chain,
		// including a partially filled final page.
		common := max(generation.SharedPrefix(prefix, slot.live), generation.SharedPrefix(prefix, slot.prompt))
		attached = max(attached, metalKVPages(common))
	}
	return max(0, best-attached)
}

// seenPages returns cleared scratch for counting distinct physical pages
// while the caller holds the decoder lock.
func (p *metalPagedKV) seenPages() []bool {
	if cap(p.admissionSeen) < len(p.refs) {
		p.admissionSeen = make([]bool, len(p.refs))
	}
	seen := p.admissionSeen[:len(p.refs)]
	clear(seen)
	return seen
}
