package gpu

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"math/bits"
	"slices"

	"github.com/jxsl13/goai/internal/generation"
)

type metalKVHash [sha256.Size]byte

const pageStartRows = 8

// Copy only the IDs after the digest. A subslice would pin the entire prompt.
type metalPageStart struct {
	key   metalKVHash
	rest  [metalKVPageTokens - pageStartRows]int
	count int
}

type metalCachedPage struct {
	start      *metalPageStart
	promptKey  *metalKVHash // optional second key if generation completed a prompt page
	kind       checkpointKind
	short      bool  // checkpoint covers less than half a prefill tile
	queued     bool  // explicitly saved for a queued branch, not promoted by a hit
	partial    bool  // only a displaced partial page can transfer ownership
	rootRows   uint8 // nonzero for a fork within the first page
	key        metalKVHash
	parent     metalKVHash // key of the page before; names no page for the first
	page       uint32
	branchRows uint32 // bit n records a fork after n rows of the next page
	diskDepth  int    // one-based prefix length in pages, zero until eligible
	idle       *list.Element
	checkpoint *list.Element
	owner      int // slot charged for the recurrent checkpoint
	state      growBuffer
}

// rootFor returns the hash-chain root for KV computed under an adapter mix,
// so blocks of different mixes never match. The empty key is the plain root.
func (p *metalPagedKV) rootFor(lora string) metalKVHash {
	if lora == "" {
		return p.rootHash
	}
	digest := sha256.New()
	digest.Write(p.rootHash[:])
	digest.Write([]byte(lora))
	var key metalKVHash
	digest.Sum(key[:0])
	return key
}

func metalPrefixHash(parent metalKVHash, tokens []int) metalKVHash {
	var input [sha256.Size + 8*metalKVPageTokens]byte
	copy(input[:], parent[:])
	for i, token := range tokens {
		binary.LittleEndian.PutUint64(input[sha256.Size+8*i:], uint64(token))
	}
	return sha256.Sum256(input[:sha256.Size+8*len(tokens)])
}

// publishPrefix indexes only complete pages known to contain committed tokens.
// A duplicate retains the original physical page as the canonical cache entry.
func (p *metalPagedKV) publishPrefix(seq *metalBatchSequence, tokens []int) *metalCachedPage {
	blocks := len(tokens) / metalKVPageTokens
	if blocks == 0 {
		return nil
	}
	persist := p.diskMinPages > 0 && blocks >= p.diskMinPages
	if persist && seq.cachedBlocks < p.diskMinPages {
		// A longer request can make an already indexed short prefix
		// eligible. Revisit the chain once as it crosses the threshold.
		seq.cachedBlocks = 0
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
			entry := &metalCachedPage{key: key, parent: seq.cachedHash, page: page, short: first+metalKVPageTokens < metalBatchTile/2}
			p.pageCache[page] = entry
			p.byHash[key] = entry
			if seq.decoder != nil && seq.decoder.model != nil && seq.decoder.model.qwen35 == nil {
				p.indexPageStart(entry, seq.cachedHash, tokens[first:first+metalKVPageTokens])
			}
		}
		if persist {
			p.byHash[key].diskDepth = index + 1
		}
		seq.cachedHash = key
		seq.cachedBlocks++
	}
	return p.byHash[seq.cachedHash]
}

// matchPrefix walks the same adapter-specific hash chain for admission
// and attachment. The returned page list is scratch protected by the decoder lock.
func (p *metalPagedKV) matchPrefix(tokens []int, hybrid bool, loraKey string) ([]uint32, *metalCachedPage) {
	p.matched = p.matched[:0]
	key := p.rootFor(loraKey)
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

// A prefix digest identifies a committed token sequence without holding
// references to its KV pages.
type metalPrefixDigest struct {
	length int
	key    metalKVHash
}

func (d metalPrefixDigest) withinFirstPage() bool {
	return d.length > 0 && d.length < metalKVPageTokens
}

// matchesParked checks the adapter-specific page chain walked by
// matchPrefix. Parked states do not pin any of the pages they need.
func (p *metalPagedKV) matchesParked(saved metalPrefixDigest) bool {
	index := saved.length/metalKVPageTokens - 1
	return index >= 0 && index < len(p.matched) && p.pageCache[p.matched[index]].key == saved.key
}

func (p *metalPagedKV) matchesParkedPrompt(saved metalPrefixDigest, tokens []int, key string) bool {
	if saved.length >= metalKVPageTokens {
		return p.matchesParked(saved)
	}
	// A writable copy needs a free page. The parked state may have
	// outlived its idle tail, so check both before selecting the slot.
	if saved.length <= 0 || saved.length > len(tokens) || len(p.free) == 0 {
		return false
	}
	entry := p.byHash[saved.key]
	return entry != nil && entry.idle != nil && int(entry.rootRows) == saved.length &&
		saved.key == metalPrefixHash(p.rootFor(key), tokens[:saved.length])
}

func (s *metalPageStart) suffix() []int {
	return s.rest[:s.count]
}

func comparePageSuffix(entry *metalCachedPage, suffix []int) int {
	return slices.Compare(entry.start.suffix(), suffix)
}

// The digest fixes the adapter, preceding pages and first eight IDs.
// Keep all resident branches in suffix order within that bucket.
func (p *metalPagedKV) indexPageStart(entry *metalCachedPage, parent metalKVHash, tokens []int) {
	if len(tokens) < pageStartRows {
		return
	}
	if p.byStart == nil {
		p.byStart = make(map[metalKVHash][]*metalCachedPage)
	}
	key := metalPrefixHash(parent, tokens[:pageStartRows])
	entry.start = &metalPageStart{key: key}
	entry.start.count = copy(entry.start.rest[:], tokens[pageStartRows:])
	branches := p.byStart[key]
	i, found := slices.BinarySearchFunc(branches, entry.start.suffix(), comparePageSuffix)
	if found {
		branches[i] = entry
		return
	}
	p.byStart[key] = slices.Insert(branches, i, entry)
}

func (p *metalPagedKV) removePageStart(entry *metalCachedPage) {
	start := entry.start
	if start == nil {
		return
	}
	branches := p.byStart[start.key]
	i, ok := slices.BinarySearchFunc(branches, start.suffix(), comparePageSuffix)
	if !ok || branches[i] != entry {
		return
	}
	if len(branches) == 1 {
		delete(p.byStart, start.key)
		return
	}
	branches = slices.Delete(branches, i, i+1)
	// A single long-lived conversation should not retain a burst's
	// entire backing array after the other pages have been recycled.
	if cap(branches) >= 16 && len(branches) <= cap(branches)/4 {
		branches = slices.Clone(branches)
	}
	p.byStart[start.key] = branches
}

// indexDisplacedTail lets trim put an otherwise discarded prompt
// page on the normal idle list. Leave a page that the slot will
// continue writing private, and keep the first copy of a duplicate.
func (p *metalPagedKV) indexDisplacedTail(slot, keep int, prefix *metalSlotPrefix) {
	tail := prefix.promptTail
	index := tail.length / metalKVPageTokens
	if keep > index*metalKVPageTokens || index >= len(p.pages[slot]) || p.byHash[tail.key] != nil {
		return
	}
	id := p.pages[slot][index]
	if entry := p.pageCache[id]; entry != nil {
		// Generation filled this page. Keep the full sequence
		// indexed and attach at most one prompt key per page.
		if entry.promptKey != nil {
			return
		}
		entry.promptKey = new(tail.key)
		p.byHash[tail.key] = entry
	} else {
		if p.refs[id] != 1 {
			return
		}
		entry := &metalCachedPage{key: tail.key, page: id, partial: true}
		p.byHash[tail.key] = entry
		p.pageCache[id] = entry
		p.indexPrivateStart(entry, prefix)
	}
	p.tailRows |= 1 << (tail.length % metalKVPageTokens)
}

// A preceding page can have a different canonical owner. Only use
// the live token IDs if they reproduce the original chained digest.
func (p *metalPagedKV) indexPrivateStart(entry *metalCachedPage, prefix *metalSlotPrefix) {
	end := prefix.promptTail.length
	first := end - end%metalKVPageTokens
	if end > len(prefix.live) || end-first < pageStartRows {
		return
	}
	parent := prefix.tailParent
	if first == 0 {
		parent = p.rootFor(prefix.lora)
	}
	tokens := prefix.live[first:end]
	if metalPrefixHash(parent, tokens) == entry.key {
		p.indexPageStart(entry, parent, tokens)
	}
}

// attachPromptTail runs under the decoder lock, after matching complete
// pages. The last token is known but must be replayed for fresh logits.
func (b *batchedMetalDecoder) attachPromptTail(s *metalBatchSequence, tokens []int, start int, boundary *metalCachedPage, loraKey string) {
	tail := tokens[start:]
	if len(tail) < 2 {
		return
	}
	p := b.paged
	var parent metalKVHash
	if boundary == nil {
		parent = p.rootFor(loraKey)
	} else {
		parent = boundary.key
	}
	index := start / metalKVPageTokens
	if len(tail) <= metalKVPageTokens {
		want := metalPrefixDigest{len(tokens) - 1, metalPrefixHash(parent, tail[:len(tail)-1])}
		if s.length == want.length {
			s.promptTail = want
			return
		}
		// A prompt pass can include the sampling row or leave it for decode.
		whole := metalPrefixDigest{len(tokens), metalPrefixHash(parent, tail)}
		entry := p.byHash[whole.key]
		if entry == nil {
			entry = p.byHash[want.key]
		}
		if entry != nil {
			if b.restoreTail(s.slot, index, entry) {
				s.length, s.promptTail = want.length, want
			}
			return
		}
		for _, peer := range b.slots {
			if peer != nil && peer.length >= peer.promptTail.length && (peer.promptTail == want || peer.promptTail == whole) {
				if b.copyTail(s.slot, index, p.pages[peer.slot][index]) {
					s.length, s.promptTail = want.length, want
				}
				return
			}
		}
	}

	// An edit can end the match anywhere before the sampling row.
	rows, entry := p.matchDisplacedTail(parent, tail[:len(tail)-1], s.length-start)
	if entry != nil && b.restoreTail(s.slot, index, entry) {
		s.length = start + rows
	}
}

// matchDisplacedTail looks for the longest improvement within the
// next page, even if the request crosses several page boundaries.
// Length hints survive eviction, so verify the chained key on each hit.
func (p *metalPagedKV) matchDisplacedTail(parent metalKVHash, tail []int, best int) (int, *metalCachedPage) {
	var match *metalCachedPage
	if len(p.byStart) != 0 && len(tail) >= pageStartRows && best < min(len(tail), metalKVPageTokens) {
		branches := p.byStart[metalPrefixHash(parent, tail[:pageStartRows])]
		suffix := tail[pageStartRows:]
		// All suffixes sharing a prefix form a contiguous range.
		// A longest match must be adjacent to the insertion point.
		i, _ := slices.BinarySearchFunc(branches, suffix, comparePageSuffix)
		for _, entry := range branches[max(0, i-1):min(len(branches), i+1)] {
			rows := pageStartRows + generation.SharedPrefix(suffix, entry.start.suffix())
			if rows > best {
				best, match = rows, entry
			}
		}
	}
	for mask := p.tailRows; mask != 0; {
		rows := bits.Len32(mask) - 1
		mask &^= 1 << rows
		if rows <= best {
			break
		}
		if rows > len(tail) {
			continue
		}
		if entry := p.byHash[metalPrefixHash(parent, tail[:rows])]; entry != nil {
			return rows, entry
		}
	}
	if match != nil {
		return best, match
	}
	return 0, nil
}

// A complete page stays immutable even if it matched a shorter
// prompt key. An idle partial page can transfer ownership directly.
func (b *batchedMetalDecoder) restoreTail(slot, index int, entry *metalCachedPage) bool {
	if !entry.partial {
		return b.copyTail(slot, index, entry.page)
	}
	if entry.idle == nil {
		return false
	}
	id := b.evictIdlePage(entry.idle)
	b.paged.trim(slot, index)
	b.paged.appendPage(slot, id)
	return true
}

func (b *batchedMetalDecoder) takePagedPage() uint32 {
	p := b.paged
	if n := len(p.free); n > 0 {
		id := p.free[n-1]
		p.free = p.free[:n-1]
		return id
	}
	return b.evictIdlePage(p.idle.Front())
}

func (b *batchedMetalDecoder) evictIdlePage(e *list.Element) uint32 {
	p := b.paged
	entry := e.Value.(*metalCachedPage)
	b.spillPage(entry, false)
	b.spillCheckpoint(entry, false)
	p.idle.Remove(entry.idle)
	delete(p.byHash, entry.key)
	p.removePageStart(entry)
	if entry.promptKey != nil {
		delete(p.byHash, *entry.promptKey)
	}
	p.pageCache[entry.page] = nil
	b.releasePrefixState(p.takeCheckpoint(entry))
	return entry.page
}

// copyBranchPage may recycle an idle page when the pool has no spare.
// Keep the chain just walked by matchPrefix and all recurrent snapshots
// intact. On exact replay the source can itself be idle and beyond
// the matched chain, which excludes the final sampling token.
func (b *batchedMetalDecoder) copyBranchPage(src uint32) (uint32, bool) {
	p := b.paged
	if len(p.free) == 0 && p.idle.Len() > 0 {
		keep := p.seenPages()
		keep[src] = true
		for _, id := range p.matched {
			keep[id] = true
		}
		for e := p.idle.Front(); e != nil; e = e.Next() {
			entry := e.Value.(*metalCachedPage)
			if !keep[entry.page] && entry.state.b == nil {
				p.free = append(p.free, b.evictIdlePage(e))
				break
			}
		}
	}
	return b.copyPagedKV(src)
}

// A prompt fork can end between full pages. Keep an evictable copy of
// the partial page so the leader and all followers can continue writing.
func (b *batchedMetalDecoder) rememberPagedCheckpoint(seq *metalBatchSequence, tokens []int, kind checkpointKind) {
	p := b.paged
	entry := p.publishPrefix(seq, tokens)
	rootReplay := seq.replayPrefix && kind == promptCheckpoint && len(tokens) >= pageStartRows && len(tokens) < metalKVPageTokens
	if entry == nil && !rootReplay {
		return
	}
	if rows := len(tokens) % metalKVPageTokens; rows != 0 {
		parent := entry
		var parentKey metalKVHash
		if rootReplay {
			parentKey = p.rootFor(seq.loraKey())
		} else {
			parentKey = parent.key
		}
		key := metalPrefixHash(parentKey, tokens[len(tokens)-rows:])
		entry = p.byHash[key]
		if entry == nil {
			if len(p.free) == 0 && p.idle.Len() > 0 {
				// A duplicate prompt may use different physical pages.
				p.matchPrefix(tokens, true, seq.loraKey())
			}
			page, ok := b.copyBranchPage(p.pages[seq.slot][len(tokens)/metalKVPageTokens])
			if !ok {
				return
			}
			entry = &metalCachedPage{key: key, parent: parentKey, page: page, short: len(tokens) < metalBatchTile/2}
			entry.idle = p.idle.PushBack(entry)
			p.pageCache[page] = entry
			p.byHash[key] = entry
		}
		if rootReplay {
			entry.rootRows = uint8(rows)
		} else {
			parent.branchRows |= 1 << rows
		}
	}
	if p.reuseCheckpoint(entry, kind) {
		return
	}
	if rootReplay && p.rootBranches[1] != nil && seq.parkRootReplay(entry) {
		return
	}
	// Allow two alternating headers. Accumulating tiny branches
	// can crowd out the private replay needed to start the next one.
	var state growBuffer
	if rootReplay && p.rootBranches[0] != nil {
		victim := p.rootBranches[1]
		// Keep room for the incoming prompt and a concurrent stream.
		size := b.snapshotBytes()
		if victim == nil && (seq.maxSnapshots == 2 || 4*size > metalPrefixCheckpointBytes ||
			seq.cacheBytes > 0 && seq.cacheBytes < 4*size+2*p.layout.pageBytes) {
			victim = p.rootBranches[0]
		}
		if victim != nil {
			state = p.takeCheckpoint(victim)
		}
	}
	// The branch now has an independent copy of the writable tail.
	// Move the existing prompt snapshot only after that copy succeeds.
	if seq.replayPrefix && kind == promptCheckpoint {
		slot := &b.prefixes[seq.slot]
		if slot.state.b != nil && !slot.promptMTP && slices.Equal(slot.prompt, tokens) {
			if state.b != nil {
				b.releasePrefixState(state)
			}
			p.installCheckpoint(entry, seq.slot, kind, slot.state)
			slot.state = growBuffer{}
			slot.prompt = nil
			return
		}
	}
	if state.b == nil {
		state = seq.promptState()
	}
	if state.b == nil {
		return
	}
	if err := b.copySlotState(state.b, seq.slot, false); err != nil {
		b.releasePrefixState(state)
		return
	}
	p.installCheckpoint(entry, seq.slot, kind, state)
}

// publishReplay transfers a completed scan snapshot to its cache owner.
// A partial page before the sampling row stays private to the slot.
func (b *batchedMetalDecoder) publishReplay(seq *metalBatchSequence, prefix []int, state growBuffer, kind checkpointKind) {
	p := b.paged
	entry := p.publishPrefix(seq, prefix)
	if len(prefix)%metalKVPageTokens != 0 {
		slot := &b.prefixes[seq.slot]
		slot.prompt, slot.state = slices.Clone(prefix), state
		return
	}
	if entry == nil || p.reuseCheckpoint(entry, kind) {
		b.releasePrefixState(state)
		return
	}
	p.installCheckpoint(entry, seq.slot, kind, state)
}

func (p *metalPagedKV) reuseCheckpoint(entry *metalCachedPage, kind checkpointKind) bool {
	if entry.state.b == nil {
		return false
	}
	entry.queued = entry.queued || kind == branchCheckpoint
	entry.kind = max(entry.kind, kind)
	p.touchCheckpoint(entry)
	return true
}

func (p *metalPagedKV) touchCheckpoint(entry *metalCachedPage) {
	if p.rootBranches[1] == entry {
		p.rootBranches[0], p.rootBranches[1] = entry, p.rootBranches[0]
	}
	p.states.MoveToBack(entry.checkpoint)
}

func (p *metalPagedKV) installCheckpoint(entry *metalCachedPage, owner int, kind checkpointKind, state growBuffer) {
	entry.queued = kind == branchCheckpoint
	entry.kind = kind
	entry.owner = owner
	entry.state = state
	entry.checkpoint = p.states.PushBack(entry)
	if entry.rootRows != 0 {
		p.rootBranches[1], p.rootBranches[0] = p.rootBranches[0], entry
	}
}

func (p *metalPagedKV) takeCheckpoint(entry *metalCachedPage) growBuffer {
	if entry.checkpoint == nil {
		return growBuffer{}
	}
	p.states.Remove(entry.checkpoint)
	if entry.rootRows != 0 {
		if p.rootBranches[0] == entry {
			p.rootBranches[0] = p.rootBranches[1]
		}
		p.rootBranches[1] = nil
	}
	entry.checkpoint = nil
	state := entry.state
	entry.state = growBuffer{}
	return state
}

// matchBranch checks complete pages first, then the shorter root replay.
// Branch lengths are hints. Their pages and recurrent states can
// be evicted independently of the parent.
func (p *metalPagedKV) matchBranch(tokens []int, lora string, best int) (int, *metalCachedPage) {
	for i := len(p.matched); i > 0 && (i+1)*metalKVPageTokens > best; i-- {
		parent := p.pageCache[p.matched[i-1]]
		start := i * metalKVPageTokens
		for mask := parent.branchRows; mask != 0; {
			rows := bits.Len32(mask) - 1
			mask &^= 1 << rows
			end := start + rows
			if end <= best {
				return 0, nil
			}
			if end > len(tokens) {
				continue
			}
			entry := p.byHash[metalPrefixHash(parent.key, tokens[start:end])]
			if entry != nil && entry.state.b != nil {
				return end, entry
			}
		}
	}
	var match *metalCachedPage
	for _, root := range p.rootBranches {
		if root == nil {
			break
		}
		if n := int(root.rootRows); n > best && n <= len(tokens) && metalPrefixHash(p.rootFor(lora), tokens[:n]) == root.key {
			best, match = n, root
		}
	}
	if match != nil {
		return best, match
	}
	return 0, nil
}
