package gpu

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
)

type metalKVHash [sha256.Size]byte

type metalCachedPage struct {
	key        metalKVHash
	page       uint32
	idle       *list.Element
	checkpoint *list.Element
	state      growBuffer
}

// rootFor returns the hash-chain root for KV computed under an adapter mix,
// so blocks of different mixes never match. The empty key is the plain root.
func (p *metalPagedKV) rootFor(lora string) metalKVHash {
	if lora == "" {
		return p.rootHash
	}
	return sha256.Sum256(append(p.rootHash[:], lora...))
}

func metalPrefixHash(parent metalKVHash, tokens []int) metalKVHash {
	var input [sha256.Size + 8*metalKVPageTokens]byte
	copy(input[:], parent[:])
	for i, token := range tokens {
		binary.LittleEndian.PutUint64(input[sha256.Size+8*i:], uint64(token))
	}
	return sha256.Sum256(input[:])
}

// publishPrefix indexes only complete pages known to contain committed tokens.
// A duplicate retains the original physical page as the canonical cache entry.
func (p *metalPagedKV) publishPrefix(seq *metalBatchSequence, tokens []int) *metalCachedPage {
	blocks := len(tokens) / metalKVPageTokens
	if blocks == 0 {
		return nil
	}
	if seq.cachedBlocks == 0 {
		seq.cachedHash = p.rootFor(seq.loraKey())
	}
	for seq.cachedBlocks < blocks {
		index := seq.cachedBlocks
		first := index * metalKVPageTokens
		key := metalPrefixHash(seq.cachedHash, tokens[first:first+metalKVPageTokens])
		if p.byHash[key] == nil {
			page := p.pages[seq.slot][index]
			entry := &metalCachedPage{key: key, page: page}
			p.pageCache[page] = entry
			p.byHash[key] = entry
		}
		seq.cachedHash = key
		seq.cachedBlocks++
	}
	return p.byHash[seq.cachedHash]
}

// matchPrefix walks the hash chain without retaining pages. The caller holds
// the decoder lock through the subsequent attach, so no page can be evicted.
func (p *metalPagedKV) matchPrefix(tokens []int, hybrid bool) ([]uint32, *metalCachedPage) {
	return p.matchPrefixFrom(tokens, hybrid, p.rootHash)
}

// matchPrefixFrom is matchPrefix along the chain of an adapter mix's root.
func (p *metalPagedKV) matchPrefixFrom(tokens []int, hybrid bool, root metalKVHash) ([]uint32, *metalCachedPage) {
	p.matched = p.matched[:0]
	key := root
	var best *metalCachedPage
	var length int
	for first := 0; first+metalKVPageTokens <= len(tokens); first += metalKVPageTokens {
		key = metalPrefixHash(key, tokens[first:first+metalKVPageTokens])
		entry := p.byHash[key]
		if entry == nil {
			break
		}
		p.matched = append(p.matched, entry.page)
		if !hybrid || entry.state.b != nil {
			best, length = entry, len(p.matched)
		}
	}
	return p.matched[:length], best
}

func (b *batchedMetalDecoder) takePagedPage() uint32 {
	p := b.paged
	if n := len(p.free); n > 0 {
		id := p.free[n-1]
		p.free = p.free[:n-1]
		return id
	}
	entry := p.idle.Front().Value.(*metalCachedPage)
	p.idle.Remove(entry.idle)
	delete(p.byHash, entry.key)
	p.pageCache[entry.page] = nil
	b.releasePagedCheckpoint(entry)
	return entry.page
}

func (b *batchedMetalDecoder) rememberPagedCheckpoint(seq *metalBatchSequence, tokens []int) {
	entry := b.paged.publishPrefix(seq, tokens)
	if entry == nil || entry.state.b != nil || len(tokens)%metalKVPageTokens != 0 {
		return
	}
	state := b.allocatePrefixState()
	if state.b == nil {
		return
	}
	if err := b.model.copyQwen35State(state.b, seq.slot, 0, false, false); err != nil {
		b.checkpointBytes -= state.n * 4
		state.release()
		return
	}
	entry.state = state
	entry.checkpoint = b.paged.states.PushBack(entry)
}

func (b *batchedMetalDecoder) releasePagedCheckpoint(entry *metalCachedPage) {
	if entry.checkpoint != nil {
		b.paged.states.Remove(entry.checkpoint)
		entry.checkpoint = nil
		b.checkpointBytes -= entry.state.n * 4
		entry.state.release()
	}
}
