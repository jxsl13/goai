package classic

import (
	"math"
	"math/bits"
	"slices"
)

// Use a fingerprint only to find candidates. Compare all stored
// columns and values before sharing a score. A different encoding
// of the same row (for example an explicit zero) may stay separate.
func sparseFingerprint(q csrRow) uint64 {
	h := uint64(len(q.cols))
	for i, col := range q.cols {
		h = (h ^ uint64(col)) * 0x9e3779b97f4a7c15
		h = (h ^ math.Float64bits(q.vals[i])) * 0xd6e8feb86659fd93
	}
	return h ^ (h >> 32)
}

func sameSparseRow(a, b csrRow) bool {
	return slices.Equal(a.cols, b.cols) && slices.Equal(a.vals, b.vals)
}

// A bounded sample avoids constructing a table for mostly unique
// observations. A missed repeat only affects the choice of kernel.
func (x *CSR) repeats() bool {
	n := len(x.RowPtr) - 1
	var seen [256]int
	hits := 0
	for j := range 128 {
		i := j*(n/128) + j*(n%128)/128
		row := x.row(i)
		slot := byte(sparseFingerprint(row))
		if id := seen[slot]; id != 0 && sameSparseRow(row, x.row(id-1)) {
			hits++
			if hits == 4 {
				return true
			}
		}
		seen[slot] = i + 1
	}
	return false
}

func (p *indexedLloyd) groupCSR() {
	x := p.csr
	n := len(x.RowPtr) - 1
	if n < 512 || !x.repeats() {
		return
	}
	// The initial unit scan already established that each stored
	// value is one. Column equality then proves full row equality.
	if p.unit {
		hash := func(i int) uint64 {
			cols := x.row(i).cols
			h := uint64(len(cols))
			// Hash pairs together to shorten the serial multiply chain.
			for len(cols) >= 2 {
				h = (h ^ uint64(cols[0]) ^ bits.RotateLeft64(uint64(cols[1]), 32)) * 0x9e3779b97f4a7c15
				cols = cols[2:]
			}
			if len(cols) > 0 {
				h = (h ^ uint64(cols[0])) * 0x9e3779b97f4a7c15
			}
			return h ^ (h >> 32)
		}
		p.owner, p.reps = groupLloyd(n, hash, func(a, b int) bool { return slices.Equal(x.row(a).cols, x.row(b).cols) })
	} else {
		// Keep scratch proportional to the row count even for wide rows.
		if period := x.repeatedPrefix(); period > 0 && x.RowPtr[period] <= n {
			p.period = period
			p.cycle = make([]lloydTerm, 0, x.RowPtr[period])
			return
		}
		hash := func(i int) uint64 { return sparseFingerprint(x.row(i)) }
		equal := func(a, b int) bool { return sameSparseRow(x.row(a), x.row(b)) }
		p.owner, p.reps = groupLloyd(n, hash, equal)
	}
	if p.reps != nil && p.unit {
		p.weight = lloydWeights(p.owner, len(p.reps))
	}
}

func lloydWeights(owner []int, n int) []int {
	weights := make([]int, n)
	for _, id := range owner {
		weights[id]++
	}
	return weights
}

// Assign compact IDs in first-occurrence order. The table stores
// one-based IDs. A fingerprint collision or long probe chain falls
// back to the full fit without changing the input.
func groupLloyd(n int, hash func(int) uint64, equal func(int, int) bool) ([]int, []int) {
	limit := n / 4
	slots := 1 << bits.Len(uint(2*limit-1))
	table := make([]int, slots)
	owner := make([]int, n)
	reps := make([]int, 0, limit)
	for i := range n {
		key := hash(i)
		pos := int(key) & (slots - 1)
		for probes := 0; ; probes++ {
			if probes == 16 {
				return nil, nil
			}
			id := table[pos] - 1
			if id < 0 {
				if len(reps) == limit {
					return nil, nil
				}
				id = len(reps)
				reps = append(reps, i)
				table[pos] = id + 1
				owner[i] = id
				break
			}
			if equal(i, reps[id]) {
				owner[i] = id
				break
			}
			if hash(reps[id]) == key {
				return nil, nil
			}
			pos = (pos + 1) & (slots - 1)
		}
	}
	return owner, reps
}

// A repeated batch can end partway through its last copy. Try the
// first recurrence only, bounding the cost of unsuccessful detection.
// Matching offsets alone is insufficient even for canonical CSR.
func (x *CSR) repeatedPrefix() int {
	n := len(x.RowPtr) - 1
	first := x.row(0)
	for m := 1; m <= n/4; m++ {
		if !sameSparseRow(first, x.row(m)) {
			continue
		}
		size := x.RowPtr[m]
		for i := m + 1; i <= n; i++ {
			if x.RowPtr[i]-x.RowPtr[i-m] != size {
				return 0
			}
		}
		if slices.Equal(x.ColInd[size:], x.ColInd[:len(x.ColInd)-size]) &&
			slices.Equal(x.Values[size:], x.Values[:len(x.Values)-size]) {
			return m
		}
		return 0
	}
	return 0
}

type lloydTerm struct {
	index int
	value float64
}

// Resolve destinations once per batch. Replay additions in input
// order because multiplying a value by its count can change rounding.
func (p *indexedLloyd) addCycles(labels, counts []int, sums []float64) {
	x := p.csr
	n := len(x.RowPtr) - 1
	copies, tail := n/len(labels), n%len(labels)
	terms := p.cycle[:0]
	end := 0
	for i, c := range labels {
		if i == tail {
			end = len(terms)
		}
		if !p.changed[c] {
			continue
		}
		counts[c] += copies
		if i < tail {
			counts[c]++
		}
		for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
			terms = append(terms, lloydTerm{c*x.Cols + x.ColInd[j], x.Values[j]})
		}
	}
	for range copies {
		for _, t := range terms {
			sums[t.index] += t.value
		}
	}
	for _, t := range terms[:end] {
		sums[t.index] += t.value
	}
}
