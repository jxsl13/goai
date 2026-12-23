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
