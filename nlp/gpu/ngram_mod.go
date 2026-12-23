package gpu

import "slices"

// ngramMod chains one-token predictions from the most recent occurrence
// of each key. A request owns its table and discards it on context shift.
type ngramMod struct {
	next        map[uint64]int // position of the token following a key
	indexed     int
	hash, power uint64
	chain       []int
	low         int
}

func (m *ngramMod) draft(cfg NgramLookup, history []int, limit int) []int {
	n, past := cfg.Size, len(history)-1
	if past <= n || limit <= 0 || cfg.Draft == 0 {
		return nil
	}
	if m.next == nil {
		m.next = make(map[uint64]int, ngramKeyCapacity(history, n, past-n))
		m.hash = ngramHash(history[:n])
		m.power = 1
		for range n {
			m.power *= ngramBase
		}
		m.indexed = n
	}
	// Leave the latest sample out of the table. It ends the query key.
	for m.indexed < past {
		i := m.indexed
		if len(m.next) < maxNgramKeys || m.next[m.hash] != 0 {
			m.next[m.hash] = i
		}
		m.hash = m.hash*ngramBase + uint64(history[i]) - m.power*uint64(history[i-n])
		m.indexed++
	}
	// Qualify the chain before trimming it to the shared verification
	// budget, which can be smaller than the configured minimum.
	want := min(cfg.Draft, max(cfg.MinDraft, limit))
	m.chain = slices.Grow(m.chain[:0], n+want)
	m.chain = append(m.chain, history[len(history)-n:]...)
	key := ngramHash(m.chain)
	for i := 0; i < want; i++ {
		end := m.next[key]
		if end == 0 || !slices.Equal(history[end-n:end], m.chain[i:i+n]) {
			if i < cfg.MinDraft {
				return nil
			}
			break
		}
		token := history[end]
		m.chain = append(m.chain, token)
		key = key*ngramBase + uint64(token) - m.power*uint64(m.chain[i])
	}
	end := min(len(m.chain), n+limit)
	return m.chain[n:end:end]
}

func (m *ngramMod) observe(proposed, accepted int) {
	if accepted*4 >= proposed {
		m.low = 0
		return
	}
	m.low++
	if m.low == 5 {
		// Learn from subsequent tokens instead of rebuilding the same bad predictions.
		clear(m.next)
		m.low = 0
	}
}
