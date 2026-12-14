package gpu

import (
	"cmp"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

// Reuse complete KV blocks. Short prefixes cost less to evaluate and the
// partial block remains private to each request.
const sharedPromptBlock = 32

// nextQwenPromptCheckpoint keeps periodic snapshots through long prompts
// and records the last reusable full page before their private tail.
func nextQwenPromptCheckpoint(pos, promptEnd int) int {
	next := pos + qwenPromptCheckpointTokens - pos%qwenPromptCheckpointTokens
	last := promptEnd - promptEnd%sharedPromptBlock
	if last >= qwenPromptCheckpointTokens && last > pos {
		return min(next, last)
	}
	return next
}

type promptPrefixFork struct {
	source, target gpudecode.BatchSequence
	length         int
}

type concurrentPromptDecoder interface {
	promptForkNeedsLiveState() bool
	forkPromptPrefixes([]promptPrefixFork) error
}

type scheduledPrefixFork struct {
	source, target *scheduledBatchRequest
	length         int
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
	b.prefixOrder = b.prefixOrder[:0]
	pending := false
	for i, r := range running {
		if r.reusePrompt && !r.mtp && len(r.history)-1 >= sharedPromptBlock {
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
	slices.SortFunc(b.prefixOrder, func(i, j int) int {
		if cmp := slices.Compare(prefix(i), prefix(j)); cmp != 0 {
			return cmp
		}
		return i - j
	})
	// Between two sorted prompts the shared prefix is the minimum shared
	// length of the adjacent pairs. Compute each pair's token match once.
	b.prefixShared = slices.Grow(b.prefixShared[:0], len(b.prefixOrder))[:len(b.prefixOrder)]
	for i := 1; i < len(b.prefixOrder); i++ {
		shared := generation.SharedPrefix(prefix(b.prefixOrder[i-1]), prefix(b.prefixOrder[i]))
		b.prefixShared[i] = shared - shared%sharedPromptBlock
	}
	b.prefillEnd = slices.Grow(b.prefillEnd, len(running))[:len(running)]
	b.prefillWait = slices.Grow(b.prefillWait, len(running))[:len(running)]
	exact := dec.promptForkNeedsLiveState()
	b.prefixCandidates = b.prefixCandidates[:0]
	defer func() { clear(b.prefixCandidates) }()
	for position, i := range b.prefixOrder {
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
			ready := min(shared, source.pos)
			ready -= ready % sharedPromptBlock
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
			if stop := b.prefillEnd[future]; stop == 0 || boundary < stop {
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
	for _, fork := range b.prefixCandidates {
		target := fork.target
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
