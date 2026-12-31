package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

// Keep hybrid checkpoints bounded independently of the already reserved KV.
const metalPrefixCheckpointBytes = 256 << 20
const qwenPromptCheckpointTokens = 512

type metalBlockCheckpoint struct {
	length int
	state  growBuffer
	paired bool // includes the draft carry for this committed KV prefix
}

type metalSlotPrefix struct {
	tailParent   metalKVHash
	promptTail   metalPrefixDigest
	idleReplay   bool // replay placed in the live state of a spare slot
	parked       metalPrefixDigest
	live, prompt []int
	state        growBuffer
	blocks       []metalBlockCheckpoint
	used         uint64
	liveMTP      *metalMTPSlot
	promptMTP    bool
	lora         string // adapter mix the slot's KV was computed with
}

func (b *batchedMetalDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	if len(prompt) == 0 {
		return nil
	}
	// Replay the final token for fresh target logits.
	return b.newSequenceForPrefix(prompt, len(prompt)-1, false)
}

func (b *batchedMetalDecoder) newSequenceForMTP(prompt []int) gpudecode.BatchSequence {
	return b.newSequenceForPrefix(prompt, max(0, len(prompt)-1), true)
}

// NewLoRASequenceForPrompt is NewSequenceForPrompt for a sequence with its own
// adapter scales. It reuses only KV computed with the same scales and returns
// nil when the scales are invalid or every slot is live.
func (b *batchedMetalDecoder) NewLoRASequenceForPrompt(prompt []int, scales []float32) gpudecode.BatchSequence {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(prompt) == 0 || b.lora.checkScales(scales) != nil {
		return nil
	}
	return b.newSequenceForPrefixLocked(prompt, len(prompt)-1, false, scales)
}

func (b *batchedMetalDecoder) newSequenceForPrefix(tokens []int, limit int, mtp bool) gpudecode.BatchSequence {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.newSequenceForPrefixLocked(tokens, limit, mtp, nil)
}

// Both dense and grouped MLX4 checkpoints can be shared by sibling
// requests. Parking a snapshot in an idle slot has a separate length policy.
func (d *Decoder) canShareHeaderState() bool {
	return d != nil && (d.denseQwen35() || d.groupsMLX4Prompt(metalBatchTile/2))
}

// A dense scan can save a header at exactly 256 tokens. On routed
// models that boundary is reserved for the first chunk of a merged pass.
func (b *batchedMetalDecoder) retainHeaderRows(rows int) bool {
	return rows > metalBatchTile/2 || rows == metalBatchTile/2 && b.model.denseQwen35()
}

// A displaced header is useful only while the matching KV page remains
// resident. If another snapshot now covers that page, its slot can yield.
func (b *batchedMetalDecoder) parkedHeader(slot int) bool {
	saved := b.prefixes[slot].parked
	if saved.length == 0 || b.paged == nil ||
		b.slotSimilarity != nil && *b.slotSimilarity == 0 {
		return false
	}
	entry := b.paged.byHash[saved.key]
	if entry == nil || entry.state.b != nil {
		return false
	}
	if saved.length < metalKVPageTokens {
		return int(entry.rootRows) == saved.length
	}
	return b.retainHeaderRows(saved.length) && entry.kind == sharedCheckpoint
}

// Prefer recycling a duplicate or ordinary history before the only
// remaining copy of a shared header. Break ties by recency.
func (b *batchedMetalDecoder) recycleBefore(i, j int) bool {
	if a, c := b.parkedHeader(i), b.parkedHeader(j); a != c {
		return !a
	}
	// A parked intermediate in an otherwise empty slot should yield
	// before an entire history, even if the intermediate is newer.
	if b.replayDepth >= 3 {
		if a, c := len(b.prefixes[i].live) == 0, len(b.prefixes[j].live) == 0; a != c {
			return a
		}
	}
	return b.prefixes[i].used < b.prefixes[j].used
}

// preferredPromptSlot scores similarity against the entire input, but
// checks recurrent state against the prefix the decoder can reuse. Return
// the winning live match to avoid scanning it twice. A negative slot
// leaves selection to the reusable-prefix search.
func (b *batchedMetalDecoder) preferredPromptSlot(tokens []int, limit int, key string) (slot, liveMatch int) {
	if b.slotSimilarity == nil || len(b.slots) < 2 {
		return -1, -1
	}
	threshold := *b.slotSimilarity
	oldest, best := -1, -1
	parked, saved := -1, 0
	replay := -1
	resume, resumable := -1, 0
	for i, seq := range b.slots {
		if seq != nil {
			continue
		}
		p := &b.prefixes[i]
		if oldest < 0 || b.recycleBefore(i, oldest) {
			oldest = i
		}
		if threshold == 0 || p.lora != key || len(tokens) == 0 {
			continue
		}
		n := generation.SharedPrefix(tokens, p.live)
		if float32(n)/float32(len(tokens)) > threshold {
			if p.idleReplay && n == len(p.live) && n <= limit && n > resumable {
				resume, resumable = i, n
			}
			if n > liveMatch {
				best, liveMatch = i, n
			}
			// An exact repeat can have two matching histories: one
			// before the sampling token and one after it.
			if n >= limit && (len(p.live) == limit || len(p.prompt) == limit && p.matchesPrompt(tokens[:limit])) {
				replay = i
			}
		}
		if n := p.parked.length; n > saved && float32(n)/float32(len(tokens)) > threshold &&
			b.paged != nil && b.paged.matchesParkedPrompt(p.parked, tokens[:limit], key) {
			parked, saved = i, n
		}
	}
	if saved > liveMatch {
		return parked, 0
	}
	if best < 0 {
		return oldest, -1
	}
	// A recurrent state cannot rewind to the end of a matching run.
	// Fall back to the longest eligible parked boundary unless the slot
	// can restore an equal or longer private prompt checkpoint.
	p := &b.prefixes[best]
	if replay >= 0 && b.paged != nil && b.model.qwen35 != nil && len(p.live) > limit && len(p.prompt) != limit {
		return replay, limit
	}
	// An idle replay can resume an extension even if the original slot
	// matched one more token and then generated past the branch.
	if resume >= 0 && resumable > saved && min(liveMatch, limit) < len(p.live) &&
		(len(p.prompt) < resumable || !p.matchesPrompt(tokens[:limit])) {
		return resume, resumable
	}
	if parked >= 0 && min(liveMatch, limit) < len(p.live) {
		if len(p.prompt) < saved || !p.matchesPrompt(tokens[:limit]) {
			return parked, 0
		}
	}
	return best, liveMatch
}

func (p *metalSlotPrefix) matchesPrompt(prefix []int) bool {
	return len(p.prompt) <= len(prefix) && slices.Equal(prefix[:len(p.prompt)], p.prompt)
}

// divergesAfter reports whether the two histories disagree beyond a saved
// checkpoint. An exact repeat can restore in place without copying a page.
func (p *metalSlotPrefix) divergesAfter(tokens []int, length int) bool {
	end := min(len(tokens), len(p.live))
	return length < end && !slices.Equal(tokens[length:end], p.live[length:end])
}

// limit excludes the token a target must replay for logits. A separate
// draft may reuse the entire prompt, including that token.
func (b *batchedMetalDecoder) newSequenceForPrefixLocked(tokens []int, limit int, mtp bool, scales []float32) gpudecode.BatchSequence {
	prefix := tokens[:limit]
	if b.model == nil {
		return nil
	}
	key := b.loraKeyFor(scales)
	if b.prefixes == nil {
		b.prefixes = make([]metalSlotPrefix, len(b.slots))
	}
	var shared []uint32
	var boundary *metalCachedPage
	if b.paged != nil && !mtp && !b.slotOnly {
		if b.model.qwen35 != nil {
			b.loadDiskCheckpoint(prefix, key)
		} else {
			b.loadDiskPrefix(prefix, key)
		}
		shared, boundary = b.paged.matchPrefix(prefix, b.model.qwen35 != nil, key)
	}
	sharedLength := len(shared) * metalKVPageTokens
	choice := b.selectPrefixSlot(tokens, limit, mtp, key, sharedLength)
	slot, length, restore, useShared := choice.slot, choice.length, choice.restore, choice.shared
	if slot < 0 {
		return nil
	}
	if useShared {
		restore = boundary.state.b
	}
	p := &b.prefixes[slot]
	if b.paged != nil {
		pool := b.paged
		if p.promptTail.length != 0 {
			keep := length
			if useShared {
				// Installing another chain replaces every page in this slot.
				keep = 0
			}
			pool.indexDisplacedTail(slot, keep, p)
			p.promptTail = metalPrefixDigest{}
		}
		var peerLength int
		var peerState buffer
		if b.model.qwen35 != nil && !mtp && length < limit && (len(pool.free) > 0 || pool.idle.Len() > 0) {
			peerLength, peerState = b.attachRecurrentPrompt(slot, prefix, key, length)
		}
		if peerState != nil {
			length, restore, useShared = peerLength, peerState, false
		} else if useShared {
			pool.installPrefix(slot, shared, length, 0)
			if boundary.checkpoint != nil {
				// A previously periodic stop now serves a real branch.
				boundary.kind = max(boundary.kind, branchCheckpoint)
				pool.states.MoveToBack(boundary.checkpoint)
			}
			b.dropSlotPrefix(slot)
		} else if p.parked.withinFirstPage() && length == p.parked.length {
			// Copy the writable tail before touching either slot. If the
			// state copy fails we can still resume in the source slot.
			entry := pool.byHash[p.parked.key]
			if tail, ok := b.copyPagedKV(entry.page); ok {
				if oldest := choice.oldest; oldest != slot && !b.parkedHeader(oldest) &&
					len(b.prefixes[oldest].live) <= 2*metalKVPageTokens && b.copyIdleState(slot, oldest, length) {
					b.prefixEpoch++
					p.used = b.prefixEpoch
					slot, p = oldest, &b.prefixes[oldest]
				}
				pool.installPrefix(slot, nil, length, tail)
				pool.idle.MoveToBack(entry.idle)
			} else {
				length = 0
			}
		} else if p.parked.length != 0 && length == p.parked.length {
			// Preserve a hot checkpoint by copying its state to an older
			// idle slot. Otherwise resume directly in the parked slot.
			if oldest := choice.oldest; oldest != slot && b.copyIdleState(slot, oldest, length) {
				b.prefixEpoch++
				p.used = b.prefixEpoch
				slot, p = oldest, &b.prefixes[oldest]
			}
			shared = pool.matched[:length/metalKVPageTokens]
			boundary = pool.pageCache[shared[len(shared)-1]]
			useShared = true
			pool.installPrefix(slot, shared, length, 0)
		} else {
			// Restoring the private prompt in its owner would discard the
			// later continuation. An empty slot can use the same checkpoint
			// and share all but the last writable KV page.
			if !mtp && !b.slotOnly && restore != nil && restore == p.state.b &&
				length == len(p.prompt) && p.divergesAfter(tokens, length) {
				if target := b.parkPrivatePrompt(slot, 0); target >= 0 {
					slot, p, restore = target, &b.prefixes[target], nil
					// Even a spare-slot copy needs a replay point before
					// the first complete page. The owner can be recycled.
					p.idleReplay = length < metalKVPageTokens
				}
			}
			if pool.protectedTail(slot, length) {
				index := length / metalKVPageTokens
				if !b.copyTail(slot, index, pool.pages[slot][index]) {
					if b.model.qwen35 != nil {
						// The recurrent state cannot rewind to the page start.
						length, restore = 0, nil
					} else {
						length = index * metalKVPageTokens
					}
				}
			}
			pool.trim(slot, metalKVPages(length))
		}
	}
	if restore != nil && b.copyPromptState(restore, slot, mtp, true) != nil {
		length = 0
		if b.paged != nil {
			b.paged.trim(slot, 0)
			b.dropSlotPrefix(slot)
		}
	}
	var draft *metalMTPSlot
	if mtp {
		switch {
		case length == 0:
			draft = new(metalMTPSlot)
		case restore != nil:
			draft = &metalMTPSlot{position: length}
		default:
			draft = p.liveMTP
		}
	}
	// Extending a saved prompt consumes its idle scan or replaces
	// the slot's private snapshot. Preserve the branch before either.
	fromSlot := length > 0 && length == len(p.live) && restore == nil && !useShared
	livePrefix := fromSlot && !p.idleReplay && length >= metalKVPageTokens
	privateReplay := restore != nil && restore == p.state.b && length == len(p.prompt)
	// Charge a whole tail page only for at least one page-start key.
	replayPrefix := length >= pageStartRows && length < limit && b.model.denseQwen35() &&
		(fromSlot && p.idleReplay || privateReplay)
	p.parked = metalPrefixDigest{}
	p.idleReplay = false
	p.live, p.liveMTP = nil, nil
	for len(p.blocks) > 0 && p.blocks[len(p.blocks)-1].length > length {
		b.releasePrefixState(p.takeBlock(len(p.blocks) - 1))
	}
	if length < len(p.prompt) {
		p.prompt = nil
		p.promptMTP = false
	}
	b.prefixEpoch++
	p.used = b.prefixEpoch
	seq := &metalBatchSequence{
		decoder: b, slot: slot, length: length, mtp: draft, lora: slices.Clone(scales),
		livePrefix: livePrefix, replayPrefix: replayPrefix,
	}
	if b.model.qwen35 != nil && b.model.qwen35.qwen4 != nil {
		seq.prompt = slices.Clone(tokens)
	}
	p.lora = key
	if useShared && length != 0 {
		seq.cachedBlocks, seq.cachedHash = len(shared), boundary.key
	}
	if !b.slotOnly && b.paged != nil && b.model.qwen35 == nil && limit == len(tokens)-1 {
		b.attachPromptTail(seq, tokens, sharedLength, boundary, key)
	}
	b.slots[slot] = seq
	return seq
}

type prefixSlotChoice struct {
	slot, oldest, length int
	restore              buffer
	shared               bool
}

// selectPrefixSlot estimates resident reuse without restoring state or changing slot ownership.
func (b *batchedMetalDecoder) selectPrefixSlot(tokens []int, limit int, mtp bool, key string, sharedLength int) prefixSlotChoice {
	prefix := tokens[:limit]
	preferred, liveMatch := b.preferredPromptSlot(tokens, limit, key)
	oldest, slot, length := -1, -1, 0
	var restore buffer
	for i, seq := range b.slots {
		if seq != nil {
			continue
		}
		p := &b.prefixes[i]
		if oldest < 0 || b.recycleBefore(i, oldest) {
			oldest = i
		}
		// A preferred checkpoint is the source. Keep track of other
		// idle destinations so a second follower can still use it.
		if preferred >= 0 && i != preferred {
			continue
		}
		if p.lora != key {
			// KV computed under another adapter mix is not reusable.
			if slot < 0 || length == 0 && p.used < b.prefixes[slot].used {
				slot, length, restore = i, 0, nil
			}
			continue
		}
		if !mtp && p.parked.length > max(length, sharedLength) && b.paged.matchesParkedPrompt(p.parked, prefix, key) {
			slot, length, restore = i, p.parked.length, nil
			continue
		}
		if sharedLength != 0 && min(len(prefix), max(len(p.live), len(p.prompt))) <= sharedLength {
			continue
		}
		common := min(liveMatch, limit)
		if common < 0 {
			common = generation.SharedPrefix(prefix, p.live)
		}
		n := common
		var checkpoint buffer
		if b.model.qwen35 != nil {
			if n < len(p.live) || mtp && p.liveMTP == nil {
				n = 0 // The live recurrent state cannot be rewound.
			}
			for _, entry := range p.blocks {
				if entry.length > common {
					break
				}
				if entry.length > n && (!mtp || entry.paired) {
					n, checkpoint = entry.length, entry.state.b
				}
			}
			if len(p.prompt) > n && (!mtp || p.promptMTP) && p.matchesPrompt(prefix) {
				n, checkpoint = len(p.prompt), p.state.b
			}
		}
		if b.paged != nil && b.paged.protectedTail(i, n) {
			if b.model.qwen35 != nil {
				if !p.idleReplay || len(b.paged.free) == 0 {
					n, checkpoint = 0, nil
				}
			} else if len(b.paged.free) == 0 && !b.canRecycleTail() {
				n -= n % metalKVPageTokens
			}
		}
		if slot < 0 || n > length || n == length && b.recycleBefore(i, slot) {
			slot, length, restore = i, n, checkpoint
		}
	}
	if oldest < 0 {
		return prefixSlotChoice{slot: -1}
	}
	useShared := sharedLength > length
	if useShared {
		slot, length, restore = oldest, sharedLength, nil
		// An exact repeat can already have a longer aligned checkpoint.
		// Leave the shorter parked source for the next divergent suffix.
		if preferred >= 0 && !b.prefixes[preferred].parked.withinFirstPage() {
			slot = preferred
		}
	}
	return prefixSlotChoice{slot: slot, oldest: oldest, length: length, restore: restore, shared: useShared}
}

// attachRecurrentPrompt chooses the longest matching checkpoint from
// busy slots and cached branches. The final partial page stays private.
func (b *batchedMetalDecoder) attachRecurrentPrompt(slot int, prefix []int, key string, best int) (int, buffer) {
	best, source, branch := b.recurrentPromptSource(prefix, key, best)
	p := b.paged
	if branch != nil {
		n := best
		tail, ok := b.copyBranchPage(branch.page)
		if !ok {
			return 0, nil
		}
		p.installPrefix(slot, p.matched, n, tail)
		p.touchCheckpoint(branch)
		p.idle.MoveToBack(branch.idle)
		b.dropSlotPrefix(slot)
		return n, branch.state.b
	}
	if source < 0 {
		return 0, nil
	}
	tail, ok := b.copyPagedKV(p.pages[source][best/metalKVPageTokens])
	if !ok {
		return 0, nil
	}
	p.installPrefix(slot, p.pages[source], best, tail)
	b.dropSlotPrefix(slot)
	return best, b.prefixes[source].state.b
}

func (b *batchedMetalDecoder) recurrentPromptSource(prefix []int, key string, best int) (int, int, *metalCachedPage) {
	source := -1
	for i, peer := range b.slots {
		saved := &b.prefixes[i]
		n := len(saved.prompt)
		if peer == nil || n <= best || n > len(prefix) || n > peer.length ||
			saved.state.b == nil || saved.lora != key || !slices.Equal(saved.prompt, prefix[:n]) {
			continue
		}
		source, best = i, n
		if best == len(prefix) {
			break
		}
	}
	p := b.paged
	if n, branch := p.matchBranch(prefix, key, best); branch != nil {
		return n, -1, branch
	}
	return best, source, nil

}

func (s *metalBatchSequence) setPromptLimits(cfg *BatchSchedulerConfig) {
	b := s.decoder
	limit, cacheBytes := cfg.MaxCheckpoints, cfg.PromptCacheBytes
	if b.paged != nil && cacheBytes > 0 && cfg.CacheIdleSlots != nil {
		s.keepSlotKV = true
		// Selection and prefix attachment have finished. The chosen pages
		// are now live, so only other slots compete for the cache.
		b.mu.Lock()
		b.trimPagedPrompts(cacheBytes, !*cfg.CacheIdleSlots)
		b.mu.Unlock()
	}
	if b.paged == nil && cacheBytes > 0 && b.snapshotBytes() > cacheBytes {
		limit = -1
	}
	s.maxSnapshots, s.cacheBytes = limit, cacheBytes
}

// A sub-page budget cannot hold even one detached page. Keep live KV
// writable instead of sealing it for an index that cannot retain it.
func (s *metalBatchSequence) slotOnlyCache() bool {
	b := s.decoder
	return b.slotOnly || s.keepSlotKV && b.disk == nil && s.cacheBytes < b.paged.layout.pageBytes
}

func (s *metalBatchSequence) RememberPrompt(tokens []int) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.slots[s.slot] != s || b.prefixes == nil || len(tokens) == 0 || len(tokens) != s.length {
		return
	}
	if s.slotOnlyCache() || s.maxSnapshots < 0 && b.model.qwen35 != nil {
		return
	}
	if b.paged != nil {
		if b.model.qwen35 != nil && len(tokens)%metalKVPageTokens == 0 {
			if s.parkActivePrompt(tokens) {
				return
			}
			b.rememberPagedCheckpoint(s, tokens, promptCheckpoint)
			return
		}
		b.paged.publishPrefix(s, tokens)
		if b.model.qwen35 == nil && len(tokens)%metalKVPageTokens != 0 && s.promptTail.length != len(tokens) {
			parent := s.cachedHash
			if s.cachedBlocks == 0 {
				parent = b.paged.rootFor(s.loraKey())
			}
			s.promptTail = metalPrefixDigest{len(tokens), metalPrefixHash(parent, tokens[s.cachedBlocks*metalKVPageTokens:])}
		}
	}
	if b.model.qwen35 == nil {
		return
	}
	p := &b.prefixes[s.slot]
	if slices.Equal(p.prompt, tokens) && (s.mtp == nil || p.promptMTP) {
		return
	}
	p.prompt = nil
	p.promptMTP = false
	if p.state.b == nil {
		if s.parkActivePrompt(tokens) {
			return
		}
		p.state = s.promptState()
		if p.state.b == nil {
			return
		}
	}
	paired := s.pairedPromptState(p.state)
	if b.copyPromptState(p.state.b, s.slot, paired, false) == nil {
		p.prompt = slices.Clone(tokens)
		p.promptMTP = paired
	}
}

// A completed request may leave its last token only in live state.
// The prompt checkpoint ends before the sampling token.
// Save the current scan before appending, so a sibling can reuse it.
func (s *metalBatchSequence) rememberLivePrefix(tokens []int) {
	if (!s.livePrefix && !s.replayPrefix) || s.maxSnapshots < 0 || s.maxSnapshots == 1 {
		return
	}
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.paged == nil || b.mtp != nil || b.lora != nil || len(s.media) != 0 || s.slotOnlyCache() ||
		!b.model.canShareHeaderState() || b.slots[s.slot] != s || len(tokens) != s.length {
		return
	}
	// Leave space for the new prompt's own replay state.
	if s.cacheBytes > 0 {
		need := 2 * b.snapshotBytes()
		if s.replayPrefix && len(tokens)%metalKVPageTokens != 0 {
			need += b.paged.layout.pageBytes
		}
		if s.cacheBytes < need {
			return
		}
	}
	if len(tokens) < metalBatchTile/2 && !s.canSaveShortCheckpoint() {
		return
	}
	// A replay was already a complete prompt. Treating it as an
	// intermediate stop lets the next allocation recycle it immediately.
	kind := tailCheckpoint
	if s.replayPrefix {
		kind = promptCheckpoint
	}
	b.rememberPagedCheckpoint(s, tokens, kind)
}

// rememberBlockPrefix retains recurrent state at a committed page or fork
// boundary. Contiguous slots identify the matching KV by their live history.
func (s *metalBatchSequence) rememberBlockPrefix(tokens []int, kind checkpointKind) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if s.slotOnlyCache() || s.maxSnapshots < 0 || b.prefixes == nil || b.model == nil || b.model.qwen35 == nil ||
		b.slots[s.slot] != s || len(tokens) != s.length {
		return
	}
	if b.paged != nil {
		if kind == midpointCheckpoint && b.replayLimit(len(b.paged.refs)) < b.replayBudget {
			kind = periodicCheckpoint
		}
		// Preserve the last position of completed requests when the
		// planned allowance has filled. Keep explicit branches and headers.
		if b.replayDepth >= 2 && kind < branchCheckpoint &&
			b.checkpointBytes+int(b.snapshotBytes()) > b.replayLimit(len(b.paged.refs)) && b.replayVictim() == nil {
			return
		}
		b.rememberPagedCheckpoint(s, tokens, kind)
		return
	}
	p := &b.prefixes[s.slot]
	if len(p.blocks) > 0 && p.blocks[len(p.blocks)-1].length >= s.length {
		return
	}
	state := s.promptState()
	if state.b == nil {
		return
	}
	paired := s.pairedPromptState(state)
	if err := b.copyPromptState(state.b, s.slot, paired, false); err != nil {
		b.releasePrefixState(state)
		return
	}
	p.blocks = append(p.blocks, metalBlockCheckpoint{length: s.length, state: state, paired: paired})
}

// Keep target state first so target-only requests can read either layout.
// An MTP checkpoint adds the two target residuals used by draft catch-up.
// Draft KV for these positions remains in the same contiguous slot.
func (b *batchedMetalDecoder) snapshotBytes() int64 {
	size := b.model.promptSnapshotBytes()
	if b.mtp != nil {
		size += int64(2*b.model.d) * 4
	}
	return size
}

func (s *metalBatchSequence) pairedPromptState(state growBuffer) bool {
	return s.mtp != nil && s.mtp.position == s.length && int64(state.n)*4 >= s.decoder.snapshotBytes()
}

func (b *batchedMetalDecoder) copyPromptState(data buffer, slot int, paired, restore bool) error {
	d := b.model
	if !paired {
		return b.copySlotState(data, slot, restore)
	}
	if err := firstErr(b.settleFolds(), b.settleMTP()); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	if err := d.recordQwen35StateCopy(r, data, 0, slot, 0, false, restore); err != nil {
		return err
	}
	size := 2 * d.d
	offset := d.qwen35StateFloats()
	src, dst := b.mtp.tail, data
	from, to := slot*size, offset
	if restore {
		src, dst, from, to = dst, src, to, from
	}
	if err := r.Blit(src, from, dst, to, size); err != nil {
		return err
	}
	return r.Finish()
}

// promptState reuses a snapshot from this slot at its limit. A shared
// checkpoint is charged once, to the slot that first saved it.
func (s *metalBatchSequence) promptState() growBuffer {
	b := s.decoder
	p := &b.prefixes[s.slot]
	// A shorter restore can invalidate the saved prompt while leaving its
	// buffer available. Reuse it before displacing any valid checkpoint.
	if p.state.b != nil && len(p.prompt) == 0 {
		state := p.state
		p.state = growBuffer{}
		return state
	}
	if s.maxSnapshots == 0 {
		return b.allocatePrefixState()
	}
	count := len(p.blocks)
	if p.state.b != nil {
		count++
	}
	if count >= s.maxSnapshots {
		return p.takePrivateState()
	}
	if b.paged != nil && count+b.paged.states.Len() >= s.maxSnapshots {
		for e := b.paged.states.Front(); e != nil; e = e.Next() {
			page := e.Value.(*metalCachedPage)
			if page.owner != s.slot {
				continue
			}
			count++
			if count == s.maxSnapshots {
				if b.preferShortCheckpoints() {
					if short := b.paged.shortCheckpoint(s.slot); short != nil {
						b.spillCheckpoint(short, false)
						return b.paged.takeCheckpoint(short)
					}
				}
				// As with the global budget, prefer an older private
				// prompt over a shared branch needed by another request.
				if p.state.b != nil {
					return p.takePrivateState()
				}
				oldest := b.paged.oldestCheckpoint(s.slot)
				b.spillCheckpoint(oldest, false)
				return b.paged.takeCheckpoint(oldest)
			}
		}
	}
	return b.allocatePrefixState()
}

func (p *metalSlotPrefix) takePrivateState() growBuffer {
	if len(p.blocks) > 0 {
		return p.takeBlock(0)
	}
	state := p.state
	p.state = growBuffer{}
	p.prompt = nil
	p.promptMTP = false
	return state
}

// SetPromptReplayBudget applies the server's memory reservation before
// scheduling starts. The library default and other model layouts stay fixed.
func (b *batchedMetalDecoder) SetPromptReplayBudget(bytes int64) {
	b.ConfigurePromptReplays(bytes, false)
}

// ConfigurePromptReplays optionally backs the excess above the ordinary
// allowance with pages that the KV pool has not committed yet.
func (b *batchedMetalDecoder) ConfigurePromptReplays(bytes int64, shareKV bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || b.paged == nil || b.slotOnly || b.mtp != nil || b.lora != nil {
		return
	}
	one := int64(len(b.slots)) * b.snapshotBytes()
	dense := shareKV && b.model.denseQwen35() && len(b.slots) <= 16
	if dense {
		if one > 4*metalPrefixCheckpointBytes {
			return
		}
	} else if one > 2*metalPrefixCheckpointBytes || !b.model.groupsMLX4Prompt(metalBatchTile/2) {
		return
	}
	if one <= 0 || bytes <= metalPrefixCheckpointBytes || bytes%one != 0 {
		return
	}
	depth := bytes / one
	if depth > 1 && (!dense || depth > 3 || bytes > 8*metalPrefixCheckpointBytes) {
		return
	}
	b.replayBudget = int(bytes)
	b.shareReplayKV = shareKV
	b.replayDepth = int(depth)
}

// Account for completed prompts as well as running streams. Partial
// prompts live in slots, while aligned prompts belong to the page cache.
func (b *batchedMetalDecoder) canGrowReplays(size int) bool {
	if b.replayBudget == 0 || b.checkpointBytes+size > b.replayLimit(len(b.paged.refs)) || b.paged.pressured() {
		return false
	}
	active, saved := 0, 0
	for i, s := range b.slots {
		if s != nil {
			active++
		} else if i < len(b.prefixes) && b.prefixes[i].state.b != nil && len(b.prefixes[i].prompt) > 0 {
			saved++
		}
	}
	if active*size > metalPrefixCheckpointBytes {
		return true
	}
	for e := b.paged.states.Front(); e != nil; e = e.Next() {
		kind := e.Value.(*metalCachedPage).kind
		if kind == promptCheckpoint || kind == tailCheckpoint && b.replayDepth >= 2 || kind == midpointCheckpoint && b.replayDepth >= 3 {
			saved++
		}
	}
	// Count only checkpoint positions covered by the plan.
	return (active+saved)*size >= b.checkpointBytes+size
}

func (b *batchedMetalDecoder) allocatePrefixState() growBuffer {
	d := b.model
	floats := int(b.snapshotBytes() / 4)
	if floats == 0 || floats > metalPrefixCheckpointBytes/4 {
		return growBuffer{}
	}
	if b.checkpointBytes+floats*4 <= metalPrefixCheckpointBytes || b.canGrowReplays(floats*4) {
		buf, err := d.ops.scratchBuffer(floats)
		if err != nil {
			return growBuffer{}
		}
		b.checkpointBytes += floats * 4
		return growBuffer{b: buf, n: floats}
	}

	if victim := b.replayVictim(); victim != nil {
		b.spillCheckpoint(victim, false)
		return b.paged.takeCheckpoint(victim)
	}

	// All snapshots on this decoder have the same size. Transfer an
	// evicted buffer without changing the budget. The caller overwrites
	// its complete recurrent state and convolution history before reuse.
	// Choose a short victim first, then use the same parking and
	// spill logic as for ordinary eviction.
	oldest := -1
	var entry *metalCachedPage
	if b.preferShortCheckpoints() {
		oldest = b.idleShortPrompt()
		if oldest < 0 {
			entry = b.paged.shortCheckpoint(-1)
		}
	}
	if oldest < 0 && entry == nil {
		// Prefer a private snapshot over a page usable by any slot.
		for i := range b.prefixes {
			p := &b.prefixes[i]
			if (p.state.b != nil || len(p.blocks) > 0) && (oldest < 0 || p.used < b.prefixes[oldest].used) {
				oldest = i
			}
		}
	}
	if oldest >= 0 && oldest < len(b.slots) && b.slots[oldest] != nil && b.preferShortCheckpoints() {
		if entry = b.paged.idlePromptBefore(len(b.prefixes[oldest].prompt)); entry != nil {
			oldest = -1
		}
	}
	if oldest >= 0 {
		p := &b.prefixes[oldest]
		if b.paged != nil && len(p.blocks) == 0 && len(p.prompt) > 0 && b.parkPrivatePrompt(oldest, p.used) < 0 {
			if state := b.recyclePeriodic(oldest); state.b != nil {
				return state
			}
		}
		return p.takePrivateState()
	}
	if b.paged != nil && b.paged.states.Len() > 0 {
		if entry == nil {
			entry = b.paged.oldestCheckpoint(-1)
		}
		if !b.parkEvictedCheckpoint(entry) && entry.kind == promptCheckpoint &&
			entry.owner < len(b.paged.pages) && slices.Contains(b.paged.pages[entry.owner], entry.page) {
			if state := b.recyclePeriodic(entry.owner); state.b != nil {
				return state
			}
		}
		b.spillCheckpoint(entry, false)
		return b.paged.takeCheckpoint(entry)
	}
	// The budget is held by live context-shift snapshots.
	return growBuffer{}
}

// If a completed prompt cannot move into a spare slot, recycle an
// intermediate checkpoint before losing the entire prompt. Never favor
// an old conversation over the latest completed one.
func (b *batchedMetalDecoder) recyclePeriodic(owner int) growBuffer {
	if owner >= len(b.slots) || b.slots[owner] != nil || len(b.prefixes[owner].live) == 0 {
		return growBuffer{}
	}
	for i, seq := range b.slots {
		// Do not sacrifice a longer prefill to retain a short history.
		if seq != nil && seq.length >= len(b.prefixes[owner].live) {
			return growBuffer{}
		}
		if seq == nil && len(b.prefixes[i].live) > 0 && b.prefixes[i].used > b.prefixes[owner].used {
			return growBuffer{}
		}
	}
	// Prefer an old idle boundary. If the running prefill owns all
	// periodic states, keep its early coverage and reuse the last stop.
	var victim *metalCachedPage
	for e := b.paged.states.Front(); e != nil; e = e.Next() {
		entry := e.Value.(*metalCachedPage)
		if entry.kind >= branchCheckpoint {
			continue
		}
		victim = entry
		if b.slots[entry.owner] == nil {
			break
		}
	}
	if victim == nil {
		return growBuffer{}
	}
	b.spillCheckpoint(victim, false)
	return b.paged.takeCheckpoint(victim)
}

// parkPrivatePrompt preserves a partial prompt state without rewinding
// its owner's continuation. Only the final writable page needs a copy. The return value
// is the destination slot, or -1. With evictBefore zero, only an empty slot
// can receive the copy.
func (b *batchedMetalDecoder) parkPrivatePrompt(owner int, evictBefore uint64) int {
	if owner < 0 || owner >= len(b.slots) || b.slots[owner] != nil {
		return -1
	}
	pool := b.paged
	p := &b.prefixes[owner]
	n := len(p.prompt)
	if p.liveMTP != nil || n%metalKVPageTokens == 0 ||
		len(pool.free) == 0 || len(p.live) <= n || !p.matchesPrompt(p.live) {
		return -1
	}
	target := b.sparePromptSlot(evictBefore, metalPrefixDigest{})
	if target < 0 {
		return -1
	}
	pages := pool.pages[owner]
	tail := pool.free[len(pool.free)-1]
	if b.settleFolds() != nil {
		return -1
	}
	r, err := b.model.ops.newRecorder()
	if err != nil {
		return -1
	}
	defer r.Free()
	if b.model.recordQwen35StateCopy(r, p.state.b, 0, target, 0, false, true) != nil ||
		b.recordPageCopy(r, pages[n/metalKVPageTokens], tail) != nil {
		return -1
	}
	// Forget any previous parked state before the copy can overwrite it.
	// Commit the page reservation only after both copies succeed.
	b.dropSlotPrefix(target)
	if r.Finish() != nil {
		return -1
	}
	pool.free = pool.free[:len(pool.free)-1]
	pool.installPrefix(target, pages, n, tail)
	b.prefixEpoch++
	// Eviction leaves a replay for later admission. A zero cutoff
	// copies the state for a branch that starts immediately.
	b.prefixes[target] = metalSlotPrefix{
		live: p.prompt, lora: p.lora, used: b.prefixEpoch,
		idleReplay: evictBefore != 0 && b.model.canShareHeaderState(),
	}
	return target
}

// sharedHeaderRows returns zero for a broken chain. A complete prefix
// visits each resident page at most once, even across many prefill tiles.
func (p *metalPagedKV) sharedHeaderRows(page *metalCachedPage) int {
	if page != nil && page.rootRows != 0 {
		return int(page.rootRows)
	}
	for depth := 1; page != nil && depth <= len(p.byHash); depth++ {
		if page.parent == p.rootHash {
			return depth * metalKVPageTokens
		}
		page = p.byHash[page.parent]
	}
	return 0
}

// parkSharedHeader moves a shared header into idle recurrent storage
// before its buffer is reused. The slot originally charged for the
// checkpoint may already serve another request.
func (b *batchedMetalDecoder) parkSharedHeader(entry *metalCachedPage) bool {
	if b.lora != nil || b.mtp != nil || b.slotSimilarity != nil && *b.slotSimilarity == 0 {
		return false
	}
	length := b.paged.sharedHeaderRows(entry)
	if !b.retainHeaderRows(length) {
		return false
	}
	saved := metalPrefixDigest{length: length, key: entry.key}
	for i := range b.prefixes {
		if b.prefixes[i].parked == saved {
			return true
		}
	}
	// A periodic checkpoint can trail the full header by almost one
	// tile. Allow a comparable idle history to yield, keeping the
	// original one-tile limit for shorter headers.
	limit := metalBatchTile
	if length >= metalBatchTile {
		limit += length
	}
	target := b.checkpointSlot(limit)
	if target < 0 {
		return false
	}
	b.dropSlotPrefix(target)
	b.paged.trim(target, 0)
	if b.copySlotState(entry.state.b, target, true) != nil {
		return false
	}
	b.prefixEpoch++
	b.prefixes[target] = metalSlotPrefix{used: b.prefixEpoch, parked: saved}
	return true
}

// parkEvictedCheckpoint saves the last full page before an idle slot's
// replay token when another request needs its checkpoint buffer. Use
// empty slots or older parked states without pinning any KV pages.
func (b *batchedMetalDecoder) parkEvictedCheckpoint(entry *metalCachedPage) bool {
	if entry.kind == sharedCheckpoint && b.model.canShareHeaderState() && b.parkSharedHeader(entry) {
		return true
	}
	owner := entry.owner
	if owner >= len(b.slots) || b.slots[owner] != nil {
		return false
	}
	p := &b.prefixes[owner]
	pages := (len(p.live) - 1) / metalKVPageTokens
	if pages <= 0 || pages > len(b.paged.pages[owner]) || b.paged.pages[owner][pages-1] != entry.page {
		return false
	}
	saved := metalPrefixDigest{length: pages * metalKVPageTokens, key: entry.key}
	target := b.sparePromptSlot(p.used, saved)
	if target < 0 {
		return false
	}
	// A failed copy can leave the destination partially overwritten.
	b.dropSlotPrefix(target)
	if b.copySlotState(entry.state.b, target, true) != nil {
		return false
	}
	b.prefixEpoch++
	b.prefixes[target] = metalSlotPrefix{parked: saved, lora: p.lora, used: b.prefixEpoch}
	return true
}

func (b *batchedMetalDecoder) sparePromptSlot(used uint64, saved metalPrefixDigest) int {
	target := -1
	for i, seq := range b.slots {
		candidate := &b.prefixes[i]
		if saved.length != 0 && candidate.parked == saved {
			return -1
		}
		if seq != nil || len(b.paged.pages[i]) != 0 || len(candidate.live) != 0 ||
			candidate.state.b != nil || len(candidate.blocks) != 0 {
			continue
		}
		if candidate.parked.length != 0 && (b.parkedHeader(i) || candidate.used >= used) {
			continue
		}
		if target < 0 || candidate.used < b.prefixes[target].used {
			target = i
		}
	}
	return target
}

func (p *metalSlotPrefix) takeBlock(i int) growBuffer {
	state := p.blocks[i].state
	p.blocks = slices.Delete(p.blocks, i, i+1)
	return state
}

func (b *batchedMetalDecoder) releasePrefixState(state growBuffer) {
	b.checkpointBytes -= state.n * 4
	state.release()
}

func (s *metalBatchSequence) RememberConsumed(tokens []int) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.prefixes != nil && b.slots[s.slot] == s && len(tokens) == s.length {
		tokens, ok := b.keepAhead(s, tokens)
		if !ok {
			return
		}
		slot := &b.prefixes[s.slot]
		// Other requests and parked checkpoints may have used slots
		// since admission. Age the completed history from its last use.
		b.prefixEpoch++
		slot.used = b.prefixEpoch
		if s.mtp != nil && s.length-s.mtp.position > 1 && b.settleMTP() != nil {
			s.mtp = nil // the residuals do not outlive the sequence
		}
		slot.live, slot.liveMTP = slices.Clone(tokens), s.mtp
		// Generated pages have no recurrent checkpoint for other slots.
		// Publishing one would seal the private tail needed to restore
		// an earlier prompt when generation crosses a page boundary.
		if b.paged != nil && b.model.qwen35 == nil && !s.slotOnlyCache() {
			b.paged.publishPrefix(s, tokens)
			slot.promptTail = metalPrefixDigest{}
			// A short eight-token prompt can leave seven rows
			// before sampling. Skip smaller partial matches.
			if tail := s.promptTail; tail.length%metalKVPageTokens >= 7 && tail.length <= s.length {
				slot.promptTail = tail
				// Duplicate physical pages need not own an index entry.
				// An unfinished tail follows the last published block.
				slot.tailParent = s.cachedHash
			}
		}
	}
}

func (b *batchedMetalDecoder) dropSlotPrefix(slot int) {
	if b.prefixes == nil {
		return
	}
	p := &b.prefixes[slot]
	b.releasePrefixState(p.state)
	for _, block := range p.blocks {
		b.releasePrefixState(block.state)
	}
	*p = metalSlotPrefix{}
}

func (b *batchedMetalDecoder) promptLoRADefaults() []float32 {
	if b.lora == nil {
		return nil
	}
	return b.lora.defaults
}

// rememberShiftState takes a private snapshot at the last full page
// before the gap. It shares the prefix cache budget but is never published.
func (s *metalBatchSequence) rememberShiftState() {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || b.model.qwen35 == nil || s.mtp != nil || b.slots[s.slot] != s || s.shiftState.state.b != nil {
		return
	}
	// Shift state must survive KV growth. Only cache entries can borrow.
	if b.shareReplayKV {
		pinned := b.snapshotBytes()
		for _, seq := range b.slots {
			if seq != nil {
				pinned += int64(seq.shiftState.state.n) * 4
			}
		}
		if pinned > metalPrefixCheckpointBytes {
			return
		}
	}
	state := b.allocatePrefixState()
	if state.b == nil {
		return
	}
	s.shiftState = metalBlockCheckpoint{length: s.length, state: state}
	if err := b.copySlotState(state.b, s.slot, false); err != nil {
		s.releaseShiftState()
	}
}

// The decoder lock protects checkpoint accounting.
func (s *metalBatchSequence) releaseShiftState() {
	s.decoder.releasePrefixState(s.shiftState.state)
	s.shiftState = metalBlockCheckpoint{}
}

// retainPrefix rewinds a live cache after a context shift. A recurrent
// model also needs the state and convolution history at that position.
func (s *metalBatchSequence) retainPrefix(keep int) int {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || s.mtp != nil || b.slots[s.slot] != s || keep <= 0 || keep > s.length {
		return 0
	}
	if b.model.qwen35 != nil {
		saved := &s.shiftState
		if saved.state.b == nil || saved.length > keep {
			return 0
		}
		if err := b.copySlotState(saved.state.b, s.slot, true); err != nil {
			return 0
		}
		keep = saved.length
	}
	if p := b.paged; p != nil {
		if p.protectedTail(s.slot, keep) {
			keep -= keep % metalKVPageTokens
			if keep == 0 {
				return 0
			}
		}
		p.trim(s.slot, metalKVPages(keep))
		if s.cachedBlocks > keep/metalKVPageTokens {
			// Rebuild the hash chain from the retained tokens on publication.
			s.cachedBlocks = 0
		}
	}
	b.dropNextDecode()
	b.replaceSlotPrefix(s, keep)
	return keep
}

// Drop the previous history while retaining the adapter identity of the
// live slot for later reuse.
func (b *batchedMetalDecoder) replaceSlotPrefix(target *metalBatchSequence, length int) {
	if b.prefixes != nil {
		key := b.prefixes[target.slot].lora
		b.dropSlotPrefix(target.slot)
		b.prefixes[target.slot].lora = key
	}
	target.promptTail = metalPrefixDigest{}
	target.length = length
}

// promptCheckpointCapacity budgets checkpoint positions for a single
// request before competition from other slots and context shifts.
// Paged checkpoints may also serve other requests while the slot is live.
func (b *batchedMetalDecoder) promptCheckpointCapacity(cacheBytes int64) int {
	size := b.snapshotBytes()
	if b.slotOnly || size == 0 || size > metalPrefixCheckpointBytes {
		return 0
	}
	capacity := int64(metalPrefixCheckpointBytes) / size
	if b.paged == nil && cacheBytes > 0 {
		// Keep the final prompt stop even when setPromptLimits suppresses
		// its snapshot. Removing stops changes projection widths and rounding.
		capacity = min(capacity, max(1, cacheBytes/size))
	}
	return int(capacity)
}

func (b *batchedMetalDecoder) promptForkNeedsLiveState() bool {
	return b.model.qwen35 != nil
}

// forkPromptPrefixes copies committed attention and recurrent state between
// active slots. Forks are ordered so a source is read before a later fork can
// overwrite it. Sequence lengths change only after the whole copy commits.
func (b *batchedMetalDecoder) forkPromptPrefixes(forks []promptPrefixFork) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.model
	if d == nil {
		return fmt.Errorf("nlp/gpu: Metal decoder is closed")
	}
	if b.paged != nil && d.qwen35 == nil {
		return b.sharePagedPrefixes(forks)
	}
	if err := firstErr(b.settleFolds(), b.settleMTP()); err != nil {
		return err
	}

	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	// Reserve tail IDs without changing the pool until the state and
	// page copies have all completed.
	var tails []uint32
	reserved := 0
	for i := range forks {
		fork := &forks[i]
		source, ok := fork.source.(*metalBatchSequence)
		target, targetOK := fork.target.(*metalBatchSequence)
		if !ok || !targetOK || source == target || source.decoder != b || target.decoder != b ||
			b.slots[source.slot] != source || b.slots[target.slot] != target ||
			(source.mtp == nil) != (target.mtp == nil) || fork.length <= target.length || fork.length > source.length ||
			(d.qwen35 != nil && fork.length != source.length) {
			return fmt.Errorf("nlp/gpu: invalid Metal prompt prefix copy")
		}
		if source.mtp != nil {
			if source.mtp.position < fork.length-1 || source.mtp.position > fork.length {
				return fmt.Errorf("nlp/gpu: draft position %d cannot fork target position %d", source.mtp.position, fork.length)
			}
			if err := b.mtp.recordFork(r, source.slot, target.slot, source.mtp.position); err != nil {
				return err
			}
		}
		if p := b.paged; p != nil && fork.length%metalKVPageTokens != 0 {
			if reserved == len(p.free) {
				// A recurrent state cannot be rounded back to a full page.
				fork.length = target.length
				continue
			}
			if tails == nil {
				tails = make([]uint32, len(forks))
			}
			reserved++
			tails[i] = p.free[len(p.free)-reserved]
			if err := b.recordPageCopy(r, p.pages[source.slot][fork.length/metalKVPageTokens], tails[i]); err != nil {
				return err
			}
		}
		if err := b.recordSlotCopy(r, source.slot, target.slot, fork.length); err != nil {
			return err
		}
	}
	if err := r.Finish(); err != nil {
		// Copy completion may be partial, so no overwritten slot stays cached.
		for _, fork := range forks {
			b.dropSlotPrefix(fork.target.(*metalBatchSequence).slot)
		}
		return err
	}
	if p := b.paged; p != nil {
		p.free = p.free[:len(p.free)-reserved]
	}
	for i, fork := range forks {
		target := fork.target.(*metalBatchSequence)
		if fork.length == target.length {
			continue
		}
		if p := b.paged; p != nil {
			var tail uint32
			if tails != nil {
				tail = tails[i]
			}
			source := fork.source.(*metalBatchSequence)
			p.installPrefix(target.slot, p.pages[source.slot], fork.length, tail)
		}
		if target.mtp != nil {
			*target.mtp = *fork.source.(*metalBatchSequence).mtp
		}
		b.replaceSlotPrefix(target, fork.length)
	}
	return nil
}

func (q *qwen35Decoder) copyDeltaSlot(r recorder, n *deltaNetBlock, source, target int) error {
	state, history := q.checkpointSizes()
	if err := r.Blit(n.state, source*state, n.state, target*state, state); err != nil {
		return err
	}
	if history > 0 {
		windows := n.history[0]
		return r.Blit(windows, source*history, windows, target*history, history)
	}
	return nil
}

// recordSlotCopy copies the recurrent state and convolution windows.
// Paged attention uses shared page IDs instead of copying contiguous KV.
func (b *batchedMetalDecoder) recordSlotCopy(r recorder, source, target, length int) error {
	d := b.model
	for i, layer := range d.blocks {
		if layer.dnet != nil {
			if err := d.qwen35.copyDeltaSlot(r, layer.dnet, source, target); err != nil {
				return err
			}
		} else if b.reconstructed != nil {
			src, dst := b.reconstructed[source][i], b.reconstructed[target][i]
			if err := r.Blit(src.k, 0, dst.k, 0, length*d.h*d.qkHead); err != nil {
				return err
			}
			if err := r.Blit(src.v, 0, dst.v, 0, length*d.h*d.vHead); err != nil {
				return err
			}
		} else if b.paged == nil {
			src, dst, n := source*d.maxLen*d.kvDim, target*d.maxLen*d.kvDim, length*d.kvDim
			if err := r.Blit(layer.kC, src, layer.kC, dst, n); err != nil {
				return err
			}
			if d.mlaCompact {
				continue
			}
			if err := r.Blit(layer.vC, src, layer.vC, dst, n); err != nil {
				return err
			}
		}
	}
	if d.qwen35 != nil {
		return d.qwen35.qwen4.moveState(func(state buffer, n int) error { return r.Blit(state, source*n, state, target*n, n) })
	}
	return nil
}

// parkPromptCheckpoint retains an otherwise skipped boundary in the
// existing state of an idle slot. Preserve private prompt snapshots
// and the newest continuation. An older branch may yield its slot
// when only its last two pages are private to that branch.
func (s *metalBatchSequence) parkPromptCheckpoint(tokens []int) {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if s.slotOnlyCache() || b.paged == nil || b.model == nil || b.model.qwen35 == nil || b.mtp != nil || b.prefixes == nil ||
		b.slots[s.slot] != s || s.maxSnapshots < 0 || len(tokens) == 0 || len(tokens) != s.length || s.length%metalKVPageTokens != 0 {
		return
	}
	target := b.checkpointSlot(0)
	if target < 0 {
		return
	}
	entry := b.paged.publishPrefix(s, tokens)
	if entry == nil || entry.state.b != nil {
		return
	}
	saved := metalPrefixDigest{length: s.length, key: entry.key}
	for i := range b.prefixes {
		if b.prefixes[i].parked == saved {
			return
		}
	}
	if b.copyIdleState(s.slot, target, s.length) {
		b.prefixEpoch++
		b.prefixes[target] = metalSlotPrefix{used: b.prefixEpoch, lora: s.loraKey(), parked: saved}
	}
}

// checkpointSlot selects an idle destination without displacing a
// private snapshot, the newest continuation or a long unrelated tail.
func (b *batchedMetalDecoder) checkpointSlot(maxReplace int) int {
	latest := -1
	for i, peer := range b.slots {
		if peer == nil && len(b.prefixes[i].live) != 0 && (latest < 0 || b.prefixes[i].used > b.prefixes[latest].used) {
			latest = i
		}
	}
	target, fallback := -1, -1
	for i, peer := range b.slots {
		p := &b.prefixes[i]
		// The current merged pass may just have parked its first
		// chunk. Keep it through the subsequent prompt-end snapshot.
		if maxReplace > 0 && p.parked.length == metalBatchTile/2 && p.used == b.prefixEpoch {
			continue
		}
		if peer != nil || i == latest || p.state.b != nil || len(p.blocks) != 0 {
			continue
		}
		if pages := b.paged.pages[i]; len(pages) > 0 {
			// A shared physical page also identifies its causal prefix.
			// Prefer short divergent tails. An older continuation
			// within the caller's limit can yield as a last resort.
			at := max(0, len(pages)-3)
			if latest < 0 || len(b.paged.pages[latest]) <= at || b.paged.pages[latest][at] != pages[at] {
				if maxReplace > 0 && len(p.live) <= maxReplace && (fallback < 0 || p.used < b.prefixes[fallback].used) {
					fallback = i
				}
				continue
			}
		}
		if target < 0 || b.recycleBefore(i, target) {
			target = i
		}
	}
	if target < 0 || fallback >= 0 && b.parkedHeader(target) {
		return fallback
	}
	return target
}

// copyIdleState copies recurrent state into a free slot under the decoder
// lock. On completion failure the target may have been partly overwritten.
func (b *batchedMetalDecoder) copyIdleState(source, target, length int) bool {
	r, err := b.model.ops.newRecorder()
	if err != nil {
		return false
	}
	defer r.Free()
	if b.recordSlotCopy(r, source, target, length) != nil {
		return false
	}
	b.dropSlotPrefix(target)
	b.paged.trim(target, 0)
	return r.Finish() == nil
}
