package gpu

import (
	"crypto/sha256"

	"github.com/jxsl13/goai/internal/generation"
)

// metalStateKey names the recurrent state at the end of a page chain. The
// page itself is stored under the chain's own key.
func metalStateKey(page metalKVHash) metalKVHash {
	return sha256.Sum256(append([]byte("recurrent state"), page[:]...))
}

// spillCheckpoint stores the recurrent state of a cached page before its
// buffer is reused. Periodic states of a longer prompt are not worth their
// size on disk. Errors only lose the copy.
//
// A state is worth nothing without every page before it, so the size limit
// trims those pages after the state.
func (b *batchedMetalDecoder) spillCheckpoint(entry *metalCachedPage, wait bool) {
	c := b.disk
	if c == nil || c.stateBytes == 0 || entry.state.b == nil || entry.kind == periodicCheckpoint || !c.reachable(entry.diskDepth) {
		return
	}
	key := metalStateKey(entry.key)
	if !c.keep(key) {
		buf, ok := entry.state.b.(byteRangeBuffer)
		if !ok || !c.accepts(key, c.stateBytes, wait) {
			return
		}
		data := make([]byte, c.stateBytes)
		if buf.DownloadBytesRange(0, data) != nil {
			return
		}
		c.store(key, data, wait)
	}
	for ; entry != nil; entry = b.paged.byHash[entry.parent] {
		// While requests run, a page is only stored when it is evicted.
		if !c.keep(entry.key) && wait {
			b.spillPage(entry, true)
		}
	}
}

// loadDiskCheckpoint restores the longest stored prefix that ends at a
// stored recurrent state, if it saves at least the configured minimum over
// what is in memory. A damaged file only shortens the restored prefix.
func (b *batchedMetalDecoder) loadDiskCheckpoint(prefix []int, loraKey string) {
	c, p := b.disk, b.paged
	if c == nil {
		return
	}
	// The state is charged to the slot that would attach it.
	owner := -1
	for i, seq := range b.slots {
		if seq == nil && (owner < 0 || b.prefixes[i].used < b.prefixes[owner].used) {
			owner = i
		}
	}
	if owner < 0 {
		return
	}
	var chain []metalKVHash
	have := b.idlePrefix(prefix, loraKey) / metalKVPageTokens
	key := p.rootFor(loraKey)
	for first := 0; first+metalKVPageTokens <= len(prefix); first += metalKVPageTokens {
		key = metalPrefixHash(key, prefix[first:first+metalKVPageTokens])
		entry := p.byHash[key]
		if entry == nil && !c.has(key) {
			break
		}
		chain = append(chain, key)
		if entry != nil && entry.state.b != nil {
			have = max(have, len(chain))
		}
	}
	for n := len(chain); n >= have+c.minPages; n-- {
		stateKey := metalStateKey(chain[n-1])
		if !c.has(stateKey) {
			continue
		}
		state, ok := c.load(stateKey, c.stateBytes)
		if !ok {
			continue
		}
		if loaded := b.loadDiskPages(chain[:n]); loaded < n {
			n = loaded + 1
			continue
		}
		b.installDiskState(p.byHash[chain[n-1]], owner, state)
		return
	}
}

func (b *batchedMetalDecoder) installDiskState(entry *metalCachedPage, owner int, data []byte) {
	state := b.allocatePrefixState()
	if state.b == nil {
		return
	}
	buf, ok := state.b.(byteRangeBuffer)
	if !ok || buf.UploadBytesRange(0, data) != nil {
		b.releasePrefixState(state)
		return
	}
	b.paged.installCheckpoint(entry, owner, tailCheckpoint, state)
}

// loadDiskPages makes the pages of chain resident and returns how many of
// them, counted from the start, are.
func (b *batchedMetalDecoder) loadDiskPages(chain []metalKVHash) int {
	c, p := b.disk, b.paged
	missing := 0
	for _, key := range chain {
		if p.byHash[key] == nil {
			missing++
		}
	}
	// A shortfall only loads fewer pages.
	_ = b.preparePagedSpace(missing)
	var pages []uint32
	var parent metalKVHash
	for _, key := range chain {
		// Making space may have evicted a page that was resident before.
		entry := p.byHash[key]
		if entry == nil {
			id, ok := b.takeLoadPage(pages)
			if !ok {
				return len(pages)
			}
			data, found := c.load(key, c.pageBytes)
			if !found || p.writePage(c, id, data) != nil {
				p.free = append(p.free, id)
				return len(pages)
			}
			entry = &metalCachedPage{key: key, parent: parent, page: id, diskDepth: len(pages) + 1}
			p.pageCache[id] = entry
			p.byHash[key] = entry
			entry.idle = p.idle.PushBack(entry)
		} else if entry.idle != nil {
			// Protect it from the pages still to come.
			p.idle.MoveToBack(entry.idle)
		}
		pages, parent = append(pages, entry.page), key
	}
	return len(pages)
}

// idlePrefix returns the longest part of prefix that an idle slot can
// continue from its own recurrent state.
func (b *batchedMetalDecoder) idlePrefix(prefix []int, loraKey string) int {
	best := 0
	for i, seq := range b.slots {
		p := &b.prefixes[i]
		if seq != nil || p.lora != loraKey {
			continue
		}
		if n := len(p.live); n > best && generation.SharedPrefix(prefix, p.live) == n {
			best = n
		}
		if len(p.prompt) > best && p.matchesPrompt(prefix) {
			best = len(p.prompt)
		}
	}
	return best
}
