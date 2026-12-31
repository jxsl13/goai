package gpu

import (
	"cmp"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

// A periodic stop can become a known fork or the end of a prompt.
// Keep the stronger use when a page serves more than one purpose.
type checkpointKind uint8

const (
	periodicCheckpoint checkpointKind = iota
	tailCheckpoint                    // one of the last two stops before the prompt end
	midpointCheckpoint
	branchCheckpoint
	promptCheckpoint
	sharedCheckpoint // in the part of a prompt that new conversations share
)

// Full blocks can be shared directly. A partial block needs a private copy.
const sharedPromptBlock = 32

// sharedPromptTokens counts only complete KV blocks. Fixed-size array
// equality lets the compiler compare a whole block at a time.
func sharedPromptTokens(a, b []int) int {
	n := 0
	for len(a) >= sharedPromptBlock && len(b) >= sharedPromptBlock {
		if *(*[sharedPromptBlock]int)(a) != *(*[sharedPromptBlock]int)(b) {
			break
		}
		n += sharedPromptBlock
		a, b = a[sharedPromptBlock:], b[sharedPromptBlock:]
	}
	return n
}

// nextQwenPromptCheckpoint keeps periodic snapshots through long prompts
// and records the last reusable full page before their private tail.
func (b *batchIteration) nextQwenPromptCheckpoint(pos, promptEnd int) int {
	limit := b.checkpointLimit
	if limit == -1 || limit == 1 {
		return promptEnd
	}
	step := b.checkpointSpacing
	last := promptEnd - promptEnd%sharedPromptBlock
	if last < min(step, qwenPromptCheckpointTokens) || last <= pos {
		return promptEnd
	}
	next := pos + min(step-pos%step, last-pos)
	if limit == 0 {
		return next
	}
	// Reserve the prompt checkpoint and any separate last full page.
	// Skip periodic stops that would be evicted during this same prefill.
	remaining := limit - 1
	if last < promptEnd {
		remaining--
	}
	if remaining == 0 {
		return last
	}
	periods := (last - 1) / step
	if periods > remaining {
		next = max(next, (periods-remaining+1)*step)
	}
	return next
}

// firstSharedChunk keeps an existing full prefill chunk when the system
// prompt ends before the first periodic checkpoint. Save at least half the
// default interval to justify a snapshot and leave space for the prompt tip.
func (b *batchIteration) firstSharedChunk(r *scheduledBatchRequest, rows int) bool {
	return r.pos == 0 && b.canSaveShared(r, rows)
}

func (b *batchIteration) canSaveShared(r *scheduledBatchRequest, rows int) bool {
	return b.needsReplay(r) && !r.mtp && !r.preempted &&
		b.checkpointSlots >= 2 && b.checkpointLimit != 1 &&
		rows >= qwenPromptCheckpointTokens/2 && rows%sharedPromptBlock == 0 &&
		rows <= r.sharedPrefix && r.sharedPrefix < b.checkpointSpacing && rows < len(r.history)-1
}

func (r *scheduledBatchRequest) sharedPageEnd() int {
	return r.sharedPrefix - r.sharedPrefix%sharedPromptBlock
}

// mergedHeaderEnd leaves one page of shared text to process on a
// cache hit. Even a short question then keeps the second chunk's
// grouped FP32 projection path, which starts at 32 rows.
func (r *scheduledBatchRequest) mergedHeaderEnd() int {
	return r.sharedPageEnd() - sharedPromptBlock
}

func (d *Decoder) denseQwen35() bool {
	return d != nil && d.qwen35 != nil && d.qwen35.qwen4 == nil && d.nExperts == 0
}

// scanHeader finds a shared page boundary inside a lone Qwen3.5 tile.
// Only the recurrent scan stops there. Projections and expert products
// keep all their rows, including those after the shared header.
func (b *batchIteration) scanHeader(solo bool, rows int) (*batchedMetalDecoder, []int) {
	if !solo || b.saveShared || len(b.prefill) != 1 || rows > metalBatchTile {
		return nil, nil
	}
	r := b.prefill[0]
	header, chunk := r.sharedPageEnd(), rows
	// After a hit on the first chunk, capture the new branch at the
	// same page the merged pass would have retained.
	if r.pos != 0 {
		chunk = metalBatchTile / 2
		if r.pos != chunk || rows > chunk || r.stream == nil || r.stream.CachedPromptTokens() != chunk {
			return nil, nil
		}
		header = r.mergedHeaderEnd()
	}
	if r.drafts || r.background || header <= r.pos || header >= r.pos+rows || !b.canSaveShared(r, header) {
		return nil, nil
	}
	d, ok := b.mixed.(*batchedMetalDecoder)
	if !ok || d.model == nil {
		return nil, nil
	}
	if d.model.denseQwen35() {
		// Dense prompts need only the paged scan, without expert merging.
		if r.pos != 0 || len(r.media) != 0 || d.lora != nil || len(d.control) != 0 || !d.canPrefillScores(rows, 0) {
			return nil, nil
		}
	} else if !d.model.groupsMLX4Prompt(rows) || !d.canMergeExperts(r.seq, chunk) {
		return nil, nil
	}
	return d, r.history[:header]
}

// keepPromptCheckpoint spreads the available snapshots over the stops
// selected by nextQwenPromptCheckpoint. Do not merge the intervening
// prefill chunks: that changes the projection widths and their rounding.
func (b *batchIteration) keepPromptCheckpoint(pos, end, queued int) bool {
	capacity := b.checkpointSlots
	if capacity == 0 {
		return true
	}
	if queued > 0 && queued < pos {
		// Later periodic snapshots must leave room for the known branch
		// under both the byte budget and the per-slot checkpoint limit.
		if b.checkpointLimit > 0 {
			capacity = min(capacity, b.checkpointLimit)
		}
		capacity--
	} else if b.checkpointLimit > 0 && b.checkpointLimit <= capacity {
		return true
	}
	// The final prompt state is saved separately. Reserve another slot
	// when its last full page precedes the end.
	last := end - end%sharedPromptBlock
	if pos == last {
		return capacity >= 2
	}
	reserved := 1
	if last < end {
		reserved++
	}
	keep := capacity - reserved
	if keep <= 0 {
		return false
	}
	periods := (last - 1) / b.checkpointSpacing
	eligible := periods
	if b.checkpointLimit > 0 {
		eligible = min(eligible, b.checkpointLimit-reserved)
	}
	if keep >= eligible {
		return true
	}
	// Keep the last stop in each equal fraction of the eligible range.
	i := pos/b.checkpointSpacing - (periods - eligible)
	// When the midpoint has a reserved state, use it instead of the
	// last stop in its own interval without increasing the number saved.
	if d, ok := b.mixed.(*batchedMetalDecoder); ok && d.replayDepth >= 3 && queued == 0 {
		mid := end/2/b.checkpointSpacing - (periods - eligible)
		if mid > 0 && mid <= eligible && (i-1)*keep/eligible == (mid-1)*keep/eligible {
			return i == mid
		}
	}
	return i*keep/eligible != (i-1)*keep/eligible
}

type promptPrefixFork struct {
	source, target gpudecode.BatchSequence
	length         int // requested prefix, reduced to the committed length on fallback
}

type concurrentPromptDecoder interface {
	promptForkNeedsLiveState() bool
	canForkPromptTail() bool
	promptLoRADefaults() []float32
	forkPromptPrefixes([]promptPrefixFork) error
}

type scheduledPrefixFork struct {
	source, target *scheduledBatchRequest
	length         int
}

// A recurrent decoder cannot rewind to a branch once prefill passes it.
// Save the best available branch for the queue head, even while other
// slots are decoding. Memoize the comparison on the waiting request so
// admission or cancellation invalidates both matches and misses.
func (s *BatchScheduler) planQueuedPrefix(running []*scheduledBatchRequest) {
	var next, leader *scheduledBatchRequest
	shared := 0
	checked := false
	for _, r := range running {
		if !r.reusePrompt || r.mtp || r.pos >= r.promptLen-1 || r.preempted {
			continue
		}
		if !checked {
			s.mu.Lock()
			if len(s.waiting) > 0 {
				next = s.waiting[0]
			}
			s.mu.Unlock()
			checked = true
			// A preempted request can return with an old plan.
			if next != nil && !next.preempted {
				if next.prefixPlanned {
					return
				}
				next.prefixPlanned = true
			}
		}
		r.queuedPrefix = 0
		if next == nil || !next.reusePrompt || next.mtp || next.preempted || !slices.Equal(r.lora, next.lora) {
			continue
		}
		n := generation.SharedPrefix(r.history[:r.promptLen-1], next.history[:next.promptLen-1])
		if n <= shared || n >= r.promptLen-1 || n < sharedPromptBlock || n != r.pos && n-r.pos < sharedPromptBlock {
			continue
		}
		leader, shared = r, n
	}
	if leader != nil {
		leader.queuedPrefix = shared
		if shared == leader.pos {
			leader.rememberBlockPrefix(shared, branchCheckpoint)
		}
	}
}

// When each prompt prefix extends the previous one, the longest
// prefill contains every shorter KV state. Let it run uninterrupted.
// The next iteration can copy the exact prefix for each sampling row.
func (b *batchIteration) nestedPrompts(running []*scheduledBatchRequest, first, last, header int) bool {
	order := b.prefixOrder[first:last]
	if len(order) < 2 {
		return false
	}
	leader := order[len(order)-1]
	longest := running[leader]
	end := len(longest.history) - 1
	short := len(running[order[0]].history) - 1
	// Keep first-page forks unchanged. Beyond a shared header,
	// a single projection tile can pay for a private tail copy.
	if short < sharedPromptBlock || short-header < 8 || short%sharedPromptBlock < 8 {
		return false
	}
	// Avoid delaying a short prompt for a much longer peer.
	if end == short || end-short >= sharedPromptBlock {
		return false
	}
	for i, index := range order {
		r := running[index]
		if !r.batchPrompt() || r.promptLen != len(r.history) || header == 0 && r.pos != longest.pos || r.pos >= short {
			return false
		}
		if i > 0 && b.prefixShared[first+i] != len(running[order[i-1]].history)-1 {
			return false
		}
	}
	return longest.hasOutputSpace()
}

func (b *batchIteration) planNestedPrompts(running []*scheduledBatchRequest, first, last int) bool {
	if !b.nestedPrompts(running, first, last, 0) {
		return b.planHeaderChains(running, first, last)
	}
	leader := b.prefixOrder[last-1]
	for _, i := range b.prefixOrder[first : last-1] {
		b.prefillWait[i] = true
	}
	b.prefillEnd[leader] = len(running[leader].history) - 1
	return true
}

// A newly computed header can still connect several nested chains.
// Fork the header to each chain leader. If the private tail cannot
// be copied, the leader starts at the last committed page boundary.
// Followers can then copy their complete prefix from the leader.
func (b *batchIteration) planHeaderChains(running []*scheduledBatchRequest, first, last int) bool {
	if last-first < 4 {
		return false
	}
	header := slices.Min(b.prefixShared[first+1 : last])
	if header < sharedPromptBlock {
		return false
	}
	var source *scheduledBatchRequest
	for _, i := range b.prefixOrder[first:last] {
		r := running[i]
		if r.pos > header {
			return false
		}
		if r.pos == header {
			source = r
		}
	}
	if source == nil {
		return false
	}
	// Validate every chain before changing the plan. A bystander
	// or a blocked leader leaves the ordinary fork planner in charge.
	lo := first
	for hi := first + 1; hi <= last; hi++ {
		if hi < last && b.prefixShared[hi] > header {
			continue
		}
		if !b.nestedPrompts(running, lo, hi, header) {
			return false
		}
		lo = hi
	}
	for j := first; j < last; j++ {
		i := b.prefixOrder[j]
		if j+1 < last && b.prefixShared[j+1] > header {
			b.prefillWait[i] = true
			continue
		}
		leader := running[i]
		b.prefillEnd[i] = len(leader.history) - 1
		if leader.pos < header {
			b.prefixCandidates = append(b.prefixCandidates, scheduledPrefixFork{source, leader, header})
		}
	}
	return true
}

// sharePromptPrefixes either reuses committed state or advances one request
// to the next shared boundary before its followers run. Higher positions win
// leadership, with admission order breaking ties, to keep dependencies acyclic.
func (b *batchIteration) sharePromptPrefixes(dec concurrentPromptDecoder, running []*scheduledBatchRequest) error {
	clear(b.prefillEnd)
	clear(b.prefillWait)
	b.prefillEnd, b.prefillWait = b.prefillEnd[:0], b.prefillWait[:0]
	if dec == nil || len(running) < 2 {
		return nil
	}
	tails := dec.canForkPromptTail()
	minimum := sharedPromptBlock
	if tails {
		minimum = 1
	}
	b.prefixOrder = b.prefixOrder[:0]
	minPos := 0
	pending := false
	for i, r := range running {
		// An MTP fork copies both live models. Only prompt rows have a
		// matching draft history suitable for another prefill.
		if r.mtp && (b.mtpForkRows == 0 || r.lora != nil || r.preempted || r.promptLen != len(r.history)) {
			continue
		}
		if r.reusePrompt && len(r.history)-1 >= minimum {
			if len(b.prefixOrder) == 0 || r.pos < minPos {
				minPos = r.pos
			}
			b.prefixOrder = append(b.prefixOrder, i)
			pending = pending || r.pos < len(r.history)-1
		}
	}
	if len(b.prefixOrder) < 2 || !pending {
		return nil
	}
	prefix := func(i int) []int {
		history := running[i].history
		return history[:len(history)-1]
	}
	// Group by draft mode and effective adapter mix before sorting by tokens.
	// Interleaved requests with compatible state then remain adjacent.
	defaults := dec.promptLoRADefaults()
	mix := func(i int) []float32 {
		if scales := running[i].lora; scales != nil {
			return scales
		}
		return defaults
	}
	slices.SortFunc(b.prefixOrder, func(i, j int) int {
		if running[i].mtp != running[j].mtp {
			if running[i].mtp {
				return 1
			}
			return -1
		}
		if order := slices.Compare(mix(i), mix(j)); order != 0 {
			return order
		}
		a, b := prefix(i), prefix(j)
		n := sharedPromptTokens(a, b)
		if cmp := slices.Compare(a[n:], b[n:]); cmp != 0 {
			return cmp
		}
		return i - j
	})
	// Between two sorted prompts the shared prefix is the minimum shared
	// length of the adjacent pairs. Compute each pair's token match once.
	var firstPageRows, minShared, shortForkRows int
	if d, ok := dec.(*batchedMetalDecoder); ok {
		firstPageRows, minShared, shortForkRows = d.firstPageRows, d.minSharedRows, d.shortForkRows
	}
	b.prefixShared = slices.Grow(b.prefixShared[:0], len(b.prefixOrder))[:len(b.prefixOrder)]
	for i := 1; i < len(b.prefixOrder); i++ {
		left, right := b.prefixOrder[i-1], b.prefixOrder[i]
		if running[left].mtp != running[right].mtp || !slices.Equal(mix(left), mix(right)) {
			b.prefixShared[i] = 0
			continue
		}
		a, c := prefix(left), prefix(right)
		n := sharedPromptTokens(a, c)
		// A complete match saves even a small tail. Otherwise
		// require a projection tile and, unless the decoder can
		// split the first page, at least one shared full page.
		if tails || running[left].mtp {
			extra := generation.SharedPrefix(a[n:], c[n:])
			if n+extra == min(len(a), len(c)) || n > 0 && extra >= 8 {
				n += extra
			} else if n == 0 && extra >= minShared {
				n = min(extra, firstPageRows)
				if shortForkRows > 0 && extra < firstPageRows {
					n = min(n, shortForkRows)
				}
			}
		}
		// Rows already held by every participant cannot advance a
		// follower. A cached system prompt must not join separate chains.
		if n <= minPos {
			n = 0
		}
		b.prefixShared[i] = n
	}
	b.prefillEnd = slices.Grow(b.prefillEnd, len(running))[:len(running)]
	b.prefillWait = slices.Grow(b.prefillWait, len(running))[:len(running)]
	exact := dec.promptForkNeedsLiveState()
	b.prefixCandidates = b.prefixCandidates[:0]
	defer func() { clear(b.prefixCandidates) }()
	for position := 0; position < len(b.prefixOrder); position++ {
		// A zero shared length separates independent groups. Planning
		// one chain must leave unrelated requests free to make progress.
		if firstPageRows != 0 && !exact && (position == 0 || b.prefixShared[position] == 0) {
			last := position + 1
			for last < len(b.prefixOrder) && b.prefixShared[last] != 0 {
				last++
			}
			if b.planNestedPrompts(running, position, last) {
				position = last - 1
				continue
			}
		}
		i := b.prefixOrder[position]
		target := running[i]
		if target.pos >= len(target.history)-1 {
			continue
		}
		copied, boundary := target.pos, target.pos
		var readySource *scheduledBatchRequest
		future := -1
		consider := func(j, shared int) {
			source := running[j]
			if source.pos < target.pos || source.pos == target.pos && j > i {
				return
			}
			if source.mtp {
				// Let the leader run its normal groups. Once its next full
				// batch could cross the fork, copy the committed state.
				// Cutting the group at the junction changes projection widths.
				if source.pos > shared {
					return
				}
				if min(b.mtpForkRows, len(prefix(j))-source.pos) > shared-source.pos {
					shared = source.pos
				}
			} else if source.pos < shared && len(prefix(i)) != len(prefix(j)) {
				// On measured models, keep the partial page when
				// both prompts have a distinct suffix. A shorter
				// prompt ending here must not split a longer one.
				if firstPageRows == 0 || shared == min(len(prefix(i)), len(prefix(j))) {
					shared -= shared % sharedPromptBlock
				}
			}
			ready := min(shared, source.pos)
			if ready < shared && !source.mtp {
				ready -= ready % sharedPromptBlock
			}
			if ready > copied && (!exact || ready == source.pos) {
				copied, readySource = ready, source
			}
			// Prefer the most advanced, then earliest, leader on equal
			// boundaries so nested followers do not hold a later slot back.
			if source.pos < shared && (shared > boundary || shared == boundary && future >= 0 &&
				(source.pos > running[future].pos || source.pos == running[future].pos && j < future)) {
				boundary, future = shared, j
			}
		}
		shared := len(prefix(i))
		for j := position; j > 0; j-- {
			shared = min(shared, b.prefixShared[j])
			if shared <= target.pos {
				break
			}
			consider(b.prefixOrder[j-1], shared)
		}
		shared = len(prefix(i))
		for j := position + 1; j < len(b.prefixOrder); j++ {
			shared = min(shared, b.prefixShared[j])
			if shared <= target.pos {
				break
			}
			consider(b.prefixOrder[j], shared)
		}
		if future >= 0 && boundary > copied {
			b.prefillWait[i] = true
			if stop := b.prefillEnd[future]; !target.mtp && (stop == 0 || boundary < stop) {
				b.prefillEnd[future] = boundary
			}
		} else if readySource != nil {
			b.prefixCandidates = append(b.prefixCandidates, scheduledPrefixFork{readySource, target, copied})
		}
	}
	// A target used as a leader must stop at its followers' boundary, even
	// when another slot already holds a longer recurrent state.
	for i, target := range running {
		stop := b.prefillEnd[i]
		if exact && stop > 0 {
			b.prefixCandidates = slices.DeleteFunc(b.prefixCandidates, func(fork scheduledPrefixFork) bool {
				return fork.target == target && fork.length > stop
			})
		}
	}
	if len(b.prefixCandidates) == 0 {
		return nil
	}
	slices.SortFunc(b.prefixCandidates, func(a, c scheduledPrefixFork) int {
		return cmp.Compare(a.source.pos, c.source.pos)
	})
	b.prefixForks = b.prefixForks[:0]
	defer func() { clear(b.prefixForks) }()
	for _, fork := range b.prefixCandidates {
		b.prefixForks = append(b.prefixForks, promptPrefixFork{fork.source.seq, fork.target.seq, fork.length})
	}
	if err := dec.forkPromptPrefixes(b.prefixForks); err != nil {
		return err
	}
	for i, fork := range b.prefixCandidates {
		// A decoder without a spare page may commit only whole blocks.
		fork.length = b.prefixForks[i].length
		// Save a branch before the prompts diverge. The normal prompt
		// checkpoint already covers a complete partial-page match.
		if exact && fork.length > fork.target.pos {
			save := fork.length < b.checkpointSpacing
			if fork.length%sharedPromptBlock != 0 {
				save = fork.length+1 < len(fork.source.history)
			}
			if save {
				fork.source.rememberBlockPrefix(fork.length, branchCheckpoint)
			}
		}
		target := fork.target
		if fork.length >= sharedPromptBlock && fork.length > target.pos {
			b.sharedPage = true
		}
		saved := fork.length - target.pos
		target.pos = fork.length
		b.recordPrefixHit(saved)
		if !target.preempted {
			target.stream.cached.Add(int64(saved))
		}
	}
	return nil
}

func (b *batchIteration) recordPrefixHit(tokens int) {
	if tokens > 0 {
		b.metrics.PrefixCacheHits++
		b.metrics.PrefillTokensReused += uint64(tokens)
	}
}
