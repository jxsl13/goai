package classic

import (
	"math"
	"math/bits"
	"sync"
)

// Representative j is stored no later than its first appearance.
// Predictions can therefore expand in place from the end of the batch.
type queryBatch struct {
	rows  [][]float64
	index []int
	slots []int
}

var queryPool sync.Pool

func (b *queryBatch) release() {
	clear(b.rows)
	b.rows = b.rows[:0]
	if cap(b.index) <= 65536 {
		queryPool.Put(b)
	}
}

func sameQuery(a, b []float64) bool {
	if &a[0] == &b[0] {
		return true
	}
	for j, v := range a {
		if math.Float64bits(v) != math.Float64bits(b[j]) {
			return false
		}
	}
	return true
}

// Hash a few coordinates to find candidates. All hits are checked
// against the full row, so collisions can only cost extra searches.
func queryHash(r []float64) uint64 {
	a, b, c := math.Float64bits(r[0]), math.Float64bits(r[len(r)/2]), math.Float64bits(r[len(r)-1])
	h := a ^ bits.RotateLeft64(b, 21) ^ bits.RotateLeft64(c, 42)
	return (h ^ (h >> 32)) * 0x9e3779b97f4a7c15
}

// Sample across the batch so interleaved repetitions have a chance
// to match even when the first 128 queries are distinct.
func repeatedQueries(x [][]float64) bool {
	var seen [256]int
	hits := 0
	for j := range 128 {
		i := int(uint64(j) * uint64(len(x)) / 128)
		r := x[i]
		p := queryHash(r) >> 56
		if seen[p] != 0 && sameQuery(x[seen[p]-1], r) {
			hits++
			if hits >= 4 {
				return true
			}
		}
		seen[p] = i + 1
	}
	return false
}

// Call only after validating the row widths. Skip small batches and
// bound scratch for a single call. Abandon grouping if fewer than a
// quarter of the queries can share results.
func compactQueries(x [][]float64) *queryBatch {
	n := len(x)
	if n < 128 || n > 1<<20 || len(x[0]) == 0 || !repeatedQueries(x) {
		return nil
	}
	b, _ := queryPool.Get().(*queryBatch)
	if b == nil {
		b = new(queryBatch)
	}
	width := bits.Len(uint(n - 1))
	b.slots = grownTo(b.slots, 1<<width)
	clear(b.slots)
	b.index = grownTo(b.index, n)
	for i, r := range x {
		h := queryHash(r)
		p := int(h >> (64 - width))
		j := b.slots[p] - 1
		if j >= 0 && !sameQuery(r, b.rows[j]) {
			// A second independent slot keeps interleaved repetitions
			// useful even if the primary hash positions overlap.
			p = int(h) & (len(b.slots) - 1)
			j = b.slots[p] - 1
			if j >= 0 && !sameQuery(r, b.rows[j]) {
				j = -1
			}
		}
		if j < 0 {
			j = len(b.rows)
			b.rows = append(b.rows, r)
			b.slots[p] = j + 1
		}
		b.index[i] = j
	}
	if len(b.rows) > n*3/4 {
		b.release()
		return nil
	}
	return b
}

func expandColumns(b *queryBatch, out []float64, width int) {
	for i := len(b.index) - 1; i >= 0; i-- {
		j := b.index[i]
		copy(out[i*width:][:width], out[j*width:][:width])
	}
	b.release()
}

func expandPredictions[T int | float64](b *queryBatch, out []T) {
	for i := len(b.index) - 1; i >= 0; i-- {
		out[i] = out[b.index[i]]
	}
	b.release()
}
