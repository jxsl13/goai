package gpu

// canAdmitKV accounts for pending prompt pages and the next decode position
// of every resident request before another prompt takes a slot. Fall back to
// physical prefix accounting only when the cheap logical bound exceeds the
// pool, since shared pages can make those requests fit.
func (b *batchedMetalDecoder) canAdmitKV(running []pagedKVReservation, prompt []int, reuse bool) bool {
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
	seen := make(map[uint32]struct{})
	for _, request := range running {
		s := request.seq.(*metalBatchSequence)
		for _, id := range p.pages[s.slot] {
			if _, dup := seen[id]; dup {
				needed--
			}
			seen[id] = struct{}{}
		}
	}
	if reuse && len(prompt) > 0 && needed > capacity {
		shared, _ := p.matchPrefix(prompt[:len(prompt)-1], b.model.qwen35 != nil)
		for _, id := range shared {
			if _, active := seen[id]; active {
				needed--
			}
		}
	}
	return needed <= capacity
}
