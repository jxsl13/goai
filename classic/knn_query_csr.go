package classic

import (
	"math"
	"math/bits"
	"slices"
)

// Hashes only choose candidate slots. Compare every coordinate and
// value bit before sharing a search, including explicit signed zeros.
func knnRowHash(q csrRow) uint64 {
	n := len(q.cols)
	if n == 0 {
		return 0
	}
	// A constant-cost probe also bounds the overhead on long rows.
	h := math.Float64bits(q.vals[0]) ^ bits.RotateLeft64(math.Float64bits(q.vals[n-1]), 23)
	h ^= uint64(q.cols[0]) + bits.RotateLeft64(uint64(q.cols[n-1]), 32) + uint64(n)*0x9e3779b97f4a7c15
	return mixQueryHash(h)
}

func equalKNNRows(a, b csrRow) bool {
	return slices.Equal(a.cols, b.cols) && sameQueryTail(a.vals, b.vals)
}

// Probe neighboring pairs throughout the batch to catch runs as well
// as interleaved repetitions. Missed matches only cause extra searches.
func compactKNNRows(x CSR) *queryBatch {
	n := len(x.RowPtr) - 1
	if n < 128 || n > 1<<20 {
		return nil
	}
	var seen [128]int
	hits := 0
	pairs := min(48, n/16)
	for j := range 2 * pairs {
		i := int(uint64(j/2)*uint64(n)/uint64(pairs)) + j%2
		q := x.row(i)
		p := knnRowHash(q) >> 57
		prev := seen[p]
		if prev != 0 && equalKNNRows(q, x.row(prev-1)) {
			hits++
			if hits == 3 {
				break
			}
		}
		seen[p] = i + 1
	}
	if hits < 3 {
		return nil
	}
	b, _ := queryPool.Get().(*queryBatch)
	if b == nil {
		b = new(queryBatch)
	}
	width := bits.Len(uint(n-1)) + 1
	b.slots = grownTo(b.slots, 1<<width)
	clear(b.slots)
	b.index = grownTo(b.index, n)
	b.ids = grownTo(b.ids, n)[:0]
	for i := range n {
		q := x.row(i)
		h := knnRowHash(q)
		p := int(h >> (64 - width))
		found := false
		for probe := 0; probe < 4; probe++ {
			j := b.slots[p] - 1
			if j < 0 {
				break
			}
			if equalKNNRows(q, x.row(b.ids[j])) {
				b.index[i] = j
				found = true
				break
			}
			p = (p + 1) & (len(b.slots) - 1)
		}
		if found {
			continue
		}
		b.slots[p] = len(b.ids) + 1
		b.index[i] = len(b.ids)
		b.ids = append(b.ids, i)
		if len(b.ids) > n*3/4 {
			b.release()
			return nil
		}
	}
	return b
}
