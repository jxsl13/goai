package classic

import (
	"math"
	"math/bits"
	"sync"
)

// Representative j is stored no later than its first appearance.
// Predictions can therefore expand in place from the end of the batch.
type queryBatch struct {
	ids   []int // original row numbers for CSR representatives
	rows  [][]float64
	index []int
	slots []int // one-based input positions, zero means empty
}

var queryPool sync.Pool

func (b *queryBatch) release() {
	clear(b.rows)
	b.rows = b.rows[:0]
	if cap(b.index) <= 65536 {
		queryPool.Put(b)
	}
}

func sameQueryTail(a, b []float64) bool {
	for j, v := range a {
		if math.Float64bits(v) != math.Float64bits(b[j]) {
			return false
		}
	}
	return true
}

// Use a single varying coordinate on dense inputs. When many distinct
// rows have the same coordinate, include all features in the probe.
func mixQueryHash(h uint64) uint64 { return (h ^ (h >> 32)) * 0x9e3779b97f4a7c15 }

// Odd multipliers retain information from the low bits and distinguish
// the position of a single nonzero feature. Hash collisions are harmless
// because sameQuery always checks the complete row.
func wideQueryHash(r []float64) uint64 {
	var a, b, c, d uint64
	i := 0
	for ; i+4 <= len(r); i += 4 {
		k := uint64(2*i + 1)
		a += math.Float64bits(r[i]) * k
		b += math.Float64bits(r[i+1]) * (k + 2)
		c += math.Float64bits(r[i+2]) * (k + 4)
		d += math.Float64bits(r[i+3]) * (k + 6)
	}
	h := (a + b) + (c + d)
	for ; i < len(r); i++ {
		h += math.Float64bits(r[i]) * uint64(2*i+1)
	}
	return h
}

func repeatedQueries(x [][]float64) bool {
	_, ok := queryProbe(x)
	return ok
}

// The table stores one-based sample positions rather than row
// numbers. Three confirmed repeats justify checking the whole batch.
// If distinct rows keep sharing the sampled value, retry once with
// a full-row hash. Both passes are only heuristics for dispatch.
func queryProbe(x [][]float64) (int, bool) {
	col := 0
	for j, v := range x[0] {
		if math.Float64bits(v) != math.Float64bits(x[1][j]) {
			col = j
			break
		}
	}
	for {
		var seen [128]uint8
		hits, collisions := 0, 0
		for j := range 64 {
			i := int(uint64(j) * uint64(len(x)) / 64)
			r := x[i]
			var h uint64
			if col >= 0 {
				h = math.Float64bits(r[col])
			} else {
				h = wideQueryHash(r)
			}
			p := mixQueryHash(h) >> 57
			prev := seen[p]
			seen[p] = uint8(j + 1)
			if prev == 0 {
				continue
			}
			other := x[int(uint64(prev-1)*uint64(len(x))/64)]
			if col >= 0 && math.Float64bits(other[col]) != h {
				continue
			}
			if sameQuery(other, r) {
				hits++
				if hits >= 3 {
					return col, true
				}
			} else if col >= 0 {
				collisions++
				if collisions >= 4 {
					break
				}
			}
		}
		if collisions < 4 {
			return col, false
		}
		col = -1
	}
}

// Call only after validating the row widths. Skip small batches and
// bound scratch for a single call. Abandon grouping if fewer than a
// quarter of the queries can share results.
func compactQueries(x [][]float64) *queryBatch {
	n := len(x)
	if n < 128 || n > 1<<20 || len(x[0]) == 0 {
		return nil
	}
	col, ok := queryProbe(x)
	if !ok {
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
	// Repeated runs and interleaved blocks often match at the same
	// distance. Require two hits at the same lag before using it.
	lag, previous := 0, 0
	for i, r := range x {
		if lag > 0 && sameQuery(r, x[i-lag]) {
			b.index[i] = b.index[i-lag]
			continue
		}
		var h uint64
		if col >= 0 {
			h = math.Float64bits(r[col])
		} else {
			h = wideQueryHash(r)
		}
		h = mixQueryHash(h)
		p := int(h >> (64 - width))
		j := b.slots[p] - 1
		if j >= 0 && !sameQuery(r, x[j]) {
			// A second slot keeps interleaved repetitions
			// useful even if the primary hash positions overlap.
			if col >= 0 && math.Float64bits(r[col]) == math.Float64bits(x[j][col]) {
				h = mixQueryHash(wideQueryHash(r))
			}
			p = int(h>>16) & (len(b.slots) - 1)
			j = b.slots[p] - 1
			if j >= 0 && !sameQuery(r, x[j]) {
				j = -1
			}
		}
		if j >= 0 {
			lag = 0
			if i-j == previous {
				lag = previous
			}
			previous = i - j
			b.index[i] = b.index[j]
			continue
		}
		lag, previous = 0, 0
		b.slots[p] = i + 1
		b.index[i] = len(b.rows)
		b.rows = append(b.rows, r)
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
