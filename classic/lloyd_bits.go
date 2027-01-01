package classic

import (
	"math"
	"math/bits"
	"slices"
)

// Binary rows use indices alone. Real-valued rows use CSR storage.
// Identical dense rows can share an assignment with integer multiplicity.
type indexedLloyd struct {
	changed       []bool
	csr           *CSR
	extra         []float64
	rows          [][]uint16
	prior         []int
	owner, weight []int
}

func newBinaryLloyd(x, centers [][]float64) *indexedLloyd {
	n, d := len(x), len(x[0])
	if n < 256 || d < 64 || d > binaryMaxFeatures || len(centers) > lloydLimit || uint64(n) > 1<<53 {
		return nil
	}
	// Skip probing continuous inputs and unbounded starting centers.
	for _, row := range centers {
		for _, v := range row {
			if !(v >= 0 && v <= 1) {
				return nil
			}
		}
	}
	if !lloydCompressionCandidate(x) {
		return nil
	}
	codes := packBinaryRows(x)
	if codes == nil {
		return nil
	}
	words := len(codes) / n
	active := 0
	for _, v := range codes {
		active += bits.OnesCount64(v)
	}
	p := &indexedLloyd{changed: make([]bool, len(centers))}
	if active > n*d/8 {
		// Dense rows only pay off if many are repeated. Compact the private
		// codes in place, keeping the first occurrence of each distinct row.
		index := make(map[uint64]int)
		p.owner = make([]int, n)
		active = 0
		for i := range n {
			row := codes[i*words:][:words]
			var hash uint64
			for _, v := range row {
				hash = (hash ^ v) * 0x9e3779b97f4a7c15
			}
			id, ok := index[hash]
			if ok && !slices.Equal(row, codes[id*words:][:words]) {
				return nil
			}
			if !ok {
				id = len(index)
				if id >= n/4 {
					return nil
				}
				index[hash] = id
				p.weight = append(p.weight, 0)
				copy(codes[id*words:], row)
				for _, v := range row {
					active += bits.OnesCount64(v)
				}
			}
			p.owner[i] = id
			p.weight[id]++
		}
		n = len(index)
	}
	p.rows = make([][]uint16, n)
	p.prior = make([]int, n)
	indices := make([]uint16, 0, active)
	for i := range n {
		start := len(indices)
		for j, v := range codes[i*words:][:words] {
			for ; v != 0; v &= v - 1 {
				indices = append(indices, uint16(j*64+bits.TrailingZeros64(v)))
			}
		}
		p.rows[i] = indices[start:len(indices):len(indices)]
		p.prior[i] = -1
	}
	return p
}

// A small sample of first words rejects dense, mostly unique data.
// Collisions only affect whether to try compression. The full pass
// validates every bit and compares complete rows before merging.
func lloydCompressionCandidate(x [][]float64) bool {
	var seen [64]uint64
	used, active := 0, 0
	sample := min(512, len(x))
	for _, row := range x[:sample] {
		var word [1]uint64
		if !packBinary(word[:], row[:64]) {
			return false
		}
		active += bits.OnesCount64(word[0])
		slot := (word[0] * 0x9e3779b97f4a7c15) >> 52
		mask := uint64(1) << (slot % 64)
		if seen[slot/64]&mask == 0 {
			seen[slot/64] |= mask
			used++
		}
	}
	return active <= sample*12 || used <= sample*3/4
}

func (p *indexedLloyd) score(dst, packed []float64, i int) {
	if p.csr != nil {
		p.csr.scoreCenters(dst, packed, i)
		return
	}
	indices := p.rows[i]
	if len(indices) == 0 {
		clear(dst)
		return
	}
	if lloydPacked {
		lloydBitDots(&dst[0], &indices[0], &packed[0], len(indices), len(dst))
		return
	}
	for c := 0; c < len(dst); c += 8 {
		var a, b, u, v, e, f, g, h float64
		for _, j := range indices {
			w := packed[c+int(j)*len(dst):][:8]
			a += w[0]
			b += w[1]
			u += w[2]
			v += w[3]
			e += w[4]
			f += w[5]
			g += w[6]
			h += w[7]
		}
		*(*[8]float64)(dst[c:]) = [8]float64{a, b, u, v, e, f, g, h}
	}
}

// For binary data all sums remain integers in [0,len(x)]. Moving a row
// between clusters therefore produces the same sums as a full rescan.
func (p *indexedLloyd) update(labels, counts []int, sums []float64, d int) {
	clear(p.changed)
	if p.csr != nil {
		p.updateSparse(labels, counts, sums)
		return
	}
	for i, c := range labels {
		old := p.prior[i]
		if old == c {
			continue
		}
		p.prior[i] = c
		weight := 1
		if p.weight != nil {
			weight = p.weight[i]
		}
		p.changed[c] = true
		counts[c] += weight
		dst := sums[c*d:][:d]
		for _, j := range p.rows[i] {
			dst[j] += float64(weight)
		}
		if old >= 0 {
			p.changed[old] = true
			counts[old] -= weight
			prev := sums[old*d:][:d]
			for _, j := range p.rows[i] {
				prev[j] -= float64(weight)
			}
		}
	}
}

// Process active features separately to keep the dense four-row kernel
// free of representation checks. The movement bound is the same.
func (p *indexedLloyd) assign(lo, hi int, changes []bool, packed, cnorm, norms, gaps, movement []float64, labels []int, maxMove, slack float64) {
	var local [4 * lloydLimit]float64
	scores := local[:]
	var ids [4]int
	width := (len(cnorm) + 7) &^ 7
	n, workers := len(labels), len(changes)
	if p.extra != nil {
		scores = p.extra[lo*4*width:][:4*width]
	}
	for b := lo; b < hi; b++ {
		changed := false
		used := 0
		for i := n * b / workers; i < n*(b+1)/workers; i++ {
			if gaps[i] > 0 {
				gaps[i] -= movement[labels[i]] + maxMove + slack
				if gaps[i] > 0 {
					continue
				}
			}
			ids[used] = i
			p.score(scores[used*width:][:width], packed, i)
			used++
			if math.IsInf(slack, 1) {
				if lloydChoose(scores[:len(cnorm)], cnorm, norms, gaps, labels, i, slack) {
					changed = true
				}
				used = 0
				continue
			}
			if used == 4 {
				var rank lloydRanks
				lloydRankFour(&rank, scores[:], cnorm, width)
				for r, id := range ids {
					changed = changed || labels[id] != rank.best[r]
					labels[id] = rank.best[r]
					gaps[id] = math.Sqrt(max(0, norms[id]+rank.second[r])) - math.Sqrt(max(0, norms[id]+rank.first[r])) - slack
				}
				used = 0
			}
		}
		for r, i := range ids[:used] {
			if lloydChoose(scores[r*width:][:len(cnorm)], cnorm, norms, gaps, labels, i, slack) {
				changed = true
			}
		}
		changes[b] = changed
	}
}
