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
	if cap(p.admissionSeen) < len(p.refs) {
		p.admissionSeen = make([]bool, len(p.refs))
	}
	seen := p.admissionSeen[:len(p.refs)]
	clear(seen)
	for _, request := range running {
		s := request.seq.(*metalBatchSequence)
		for _, id := range p.pages[s.slot] {
			if seen[id] {
				needed--
			}
			seen[id] = true
		}
	}
	if reuse && len(prompt) > 0 && needed > capacity {
		prefix := prompt[:len(prompt)-1]
		key := b.loraKeyFor(scales)
		shared, _ := p.matchPrefix(prefix, b.model.qwen35 != nil, key)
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

// The scheduler holds followers until a leader reaches a shared page
// boundary. Only one leader can supply a given prefix. Charge any pages
// the candidate can already attach until the fork replaces them.
func (b *batchedMetalDecoder) pendingForkPages(running []pagedKVReservation, prefix []int, key string, attached int) int {
	best := 0
	for _, request := range running {
		if len(request.prefix) == 0 {
			continue
		}
		seq := request.seq.(*metalBatchSequence)
		common := sharedPromptTokens(prefix, request.prefix)
		if common <= best || seq.loraKey() != key {
			continue
		}
		// A recurrent state cannot be forked from beyond the boundary.
		if b.model.qwen35 != nil && seq.length > common {
			continue
		}
		best = common
	}
	if best <= attached*metalKVPageTokens {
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
	return max(0, best/metalKVPageTokens-attached)
}
