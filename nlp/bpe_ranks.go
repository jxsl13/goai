package nlp

import (
	"cmp"
	"math"
	"slices"
	"strings"
)

// Most BPE pairs fit in a pointer-free 16-byte key. Longer pairs use
// substrings of the original rule or input, so neither lookup allocates.
type mergeRanks struct {
	short map[mergeKey]int
	long  map[[2]string]int
}

const shortMergeBytes = 15

type mergeKey struct {
	data    [shortMergeBytes]byte
	lengths byte // high nibble is the split, low nibble the size including any trailing NULs
}

func shortMergeKey(piece string, cut int) mergeKey {
	var key mergeKey
	copy(key.data[:], piece)
	key.lengths = byte(cut<<4 | len(piece))
	return key
}

func newMergeRanks(count int, ruleAt func(int) string) mergeRanks {
	// Each source rule includes one separating space.
	short := 0
	for i := range count {
		if len(ruleAt(i)) <= shortMergeBytes+1 {
			short++
		}
	}
	ranks := mergeRanks{
		short: make(map[mergeKey]int, short),
		long:  make(map[[2]string]int, count-short),
	}
	// Insert earlier rules last so they win when a pair appears twice.
	for i := count - 1; i >= 0; i-- {
		rule := ruleAt(i)
		left, right, ok := strings.Cut(rule, " ")
		if !ok {
			continue
		}
		if len(rule) <= shortMergeBytes+1 {
			var key mergeKey
			copy(key.data[:], left)
			copy(key.data[len(left):], right)
			key.lengths = byte(len(left)<<4 | (len(rule) - 1))
			ranks.short[key] = i
		} else {
			ranks.long[[2]string{left, right}] = i
		}
	}
	return ranks
}

func (r mergeRanks) rank(piece string, cut int) int {
	var rank int
	var ok bool
	if len(piece) <= shortMergeBytes {
		rank, ok = r.short[shortMergeKey(piece, cut)]
	} else {
		rank, ok = r.long[[2]string{piece[:cut], piece[cut:]}]
	}
	if ok {
		return rank
	}
	return math.MaxInt
}

func (r mergeRanks) remove(piece string, cut int) {
	if len(piece) <= shortMergeBytes {
		delete(r.short, shortMergeKey(piece, cut))
	} else {
		delete(r.long, [2]string{piece[:cut], piece[cut:]})
	}
}

// ordered reconstructs the original rule order for tokenizer.json export.
func (r mergeRanks) ordered() []string {
	type rule struct {
		text string
		rank int
	}
	rules := make([]rule, 0, len(r.short)+len(r.long))
	for k, rank := range r.short {
		cut, size := k.lengths>>4, k.lengths&15
		rules = append(rules, rule{string(k.data[:cut]) + " " + string(k.data[cut:size]), rank})
	}
	for k, rank := range r.long {
		rules = append(rules, rule{k[0] + " " + k[1], rank})
	}
	slices.SortFunc(rules, func(a, b rule) int { return cmp.Compare(a.rank, b.rank) })
	out := make([]string, len(rules))
	for i, r := range rules {
		out[i] = r.text
	}
	return out
}
