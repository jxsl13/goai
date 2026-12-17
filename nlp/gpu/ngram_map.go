package gpu

import "slices"

// The index belongs to one request. Positions refer to its append-only
// history, so a context shift drops the index with the lookup gate.
type ngramIndex struct {
	keys        map[uint64]ngramMatch
	indexed     int
	hash, power uint64
	pending     uint64
}

type ngramMatch struct {
	start, hits, limit int
}

const ngramBase uint64 = 0x9e3779b185ebca87

func ngramHash(tokens []int) uint64 {
	var hash uint64
	for _, token := range tokens {
		hash = hash*ngramBase + uint64(token)
	}
	return hash
}

func (idx *ngramIndex) draft(cfg NgramLookup, history []int, prompt, limit int) []int {
	n, m, past := cfg.Size, cfg.Draft, len(history)-1
	if past < 2*n+m || limit <= 0 {
		return nil
	}
	// Skip the initial token and leave one token after each full draft.
	last := past - n - m - 1
	if idx.keys == nil {
		idx.keys = make(map[uint64]ngramMatch, min(last, 4096))
		idx.power = 1
		for range n {
			idx.power *= ngramBase
		}
		idx.hash = ngramHash(history[:n])
	}
	for idx.indexed < last {
		i := idx.indexed + 1
		idx.hash = idx.hash*ngramBase + uint64(history[i+n-1]) - idx.power*uint64(history[i-1])
		idx.indexed = i
		// A continuation must lie wholly inside the prompt or the generated text.
		inPrompt := i+n+m < prompt
		if !inPrompt && i <= prompt {
			continue
		}
		match, ok := idx.keys[idx.hash]
		if !ok {
			// Bound each request's table even on inputs with millions of distinct keys.
			if len(idx.keys) >= 1<<18 {
				continue
			}
			match = ngramMatch{start: i, limit: m}
		} else if !slices.Equal(history[match.start:match.start+n], history[i:i+n]) {
			continue
		}
		// Prefer the latest prompt occurrence over repetitions in the output.
		if inPrompt {
			match.start = i
		}
		match.hits++
		idx.keys[idx.hash] = match
	}
	suffix := history[len(history)-n:]
	key := ngramHash(suffix)
	match := idx.keys[key]
	if match.hits < cfg.MinHits || match.limit == 0 || !slices.Equal(history[match.start:match.start+n], suffix) {
		return nil
	}
	idx.pending = key
	start := match.start + n
	end := start + min(limit, match.limit)
	return history[start:end:end]
}

// A rejected continuation bounds future attempts for the same key. A
// completely accepted window may have been shortened by the batch budget.
func (idx *ngramIndex) observe(proposed, accepted int) {
	if accepted >= proposed {
		return
	}
	match := idx.keys[idx.pending]
	match.limit = max(0, accepted)
	idx.keys[idx.pending] = match
}
