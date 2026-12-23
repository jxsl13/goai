package gpu

import "slices"

// The index belongs to one request. Positions refer to its append-only
// history, so a context shift drops the index with the lookup gate.
type ngramIndex struct {
	keys        map[uint64]int          // start position of a match, always positive
	repeats     map[uint64]int          // occurrences after the first, for thresholds or voting
	limits      map[int]int             // accepted prefix by continuation position
	values      map[uint64]*ngramValues // only divergent keys in four-value mode
	indexed     int
	hash, power uint64
	pending     int
}

const (
	maxNgramKeys        = 1 << 18
	ngramSample         = 256
	ngramBase    uint64 = 0x9e3779b185ebca87
)

func ngramHash(tokens []int) uint64 {
	var hash uint64
	for _, token := range tokens {
		hash = hash*ngramBase + uint64(token)
	}
	return hash
}

// Sample across the prompt so a diverse prefix followed by repetitive
// text doesn't reserve a full table. This is only a capacity hint.
func ngramKeyCapacity(history []int, n, last int) int {
	if last <= 4096 {
		return last
	}
	seen := make(map[uint64]struct{}, ngramSample)
	step := last / ngramSample
	for i := 1; i <= ngramSample; i++ {
		start := i * step
		seen[ngramHash(history[start:start+n])] = struct{}{}
	}
	if len(seen) <= ngramSample/2 {
		return ngramSample
	}
	return min(last, maxNgramKeys)
}

func (idx *ngramIndex) draft(cfg NgramLookup, history []int, prompt, limit int) []int {
	n, m, past := cfg.Size, cfg.Draft, len(history)-1
	if past < 2*n+m || limit <= 0 {
		return nil
	}
	// Skip the initial token and leave one token after each full draft.
	last := past - n - m - 1
	if idx.keys == nil {
		idx.keys = make(map[uint64]int, ngramKeyCapacity(history, n, last))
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
		start := idx.keys[idx.hash]
		if start == 0 {
			if len(idx.keys) < maxNgramKeys {
				idx.keys[idx.hash] = i
			}
			continue
		}
		if !slices.Equal(history[start:start+n], history[i:i+n]) {
			continue
		}
		if cfg.MinHits > 1 || cfg.Mode == NgramMapK4V {
			if idx.repeats == nil {
				idx.repeats = make(map[uint64]int)
			}
			idx.repeats[idx.hash]++
		}
		if cfg.Mode == NgramMapK4V {
			idx.recordValue(history, start+n, i+n, m)
		} else if inPrompt {
			idx.keys[idx.hash] = i
		}
	}
	suffix := history[len(history)-n:]
	key := ngramHash(suffix)
	start := idx.keys[key]
	if start == 0 || idx.repeats[key] < cfg.MinHits-1 {
		return nil
	}
	if !slices.Equal(history[start:start+n], suffix) {
		return nil
	}
	start += n
	if values := idx.values[key]; values != nil {
		start = values.dominant()
		if start == 0 {
			return nil
		}
	}
	if accepted, ok := idx.limits[start]; ok {
		if accepted == 0 {
			return nil
		}
		limit = min(limit, accepted)
	}
	idx.pending = start
	end := start + min(limit, m)
	return history[start:end:end]
}

// A rejected continuation bounds future attempts for the same value. A
// completely accepted window may have been shortened by the batch budget.
func (idx *ngramIndex) observe(proposed, accepted int) {
	if accepted >= proposed {
		return
	}
	if idx.limits == nil {
		idx.limits = make(map[int]int)
	}
	idx.limits[idx.pending] = max(0, accepted)
}

// Save four counters only when a second distinct continuation appears.
// Before that, every earlier match voted for the original continuation.
func (idx *ngramIndex) recordValue(history []int, first, next, size int) {
	values := idx.values[idx.hash]
	if values == nil {
		if slices.Equal(history[first:first+size], history[next:next+size]) {
			return
		}
		if idx.values == nil {
			idx.values = make(map[uint64]*ngramValues)
		}
		values = new(ngramValues)
		values[0].start = first
		values[0].count = idx.repeats[idx.hash]
		idx.values[idx.hash] = values
	}
	values.add(history, next, size)
}

// ngramValues holds offsets into the request history, never copies of drafts.
type ngramValues [4]struct {
	start, count int
}

func (v *ngramValues) add(history []int, start, size int) {
	for i := range v {
		item := &v[i]
		if item.count == 0 {
			item.start = start
		} else if !slices.Equal(history[item.start:item.start+size], history[start:start+size]) {
			continue
		}
		item.count++
		return
	}
}

// A candidate must occur at least twice as often as all tracked alternatives combined.
func (v *ngramValues) dominant() int {
	total, best, start := 0, 0, 0
	for _, item := range v {
		total += item.count
		if item.count > best {
			best, start = item.count, item.start
		}
	}
	if best/2 < total-best {
		return 0
	}
	return start
}
