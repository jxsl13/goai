package gpu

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
		shared, _ := p.matchPrefix(prompt[:len(prompt)-1], b.model.qwen35 != nil, b.loraKeyFor(scales))
		for _, id := range shared {
			if seen[id] {
				needed--
			}
		}
	}
	return needed <= capacity
}
