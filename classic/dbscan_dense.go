package classic

import (
	"math"
	"math/bits"
)

// Use packed adjacency for moderately sized, dense problems. The score
// kernel emits one nibble per point. Keeping its layout lets expansion skip
// whole tiles of already visited points and avoids materializing index lists.
func (m *DBSCAN) packedDense(p *packedKNN, labels []int, eps2 float64) bool {
	n := len(labels)
	// Limit adjacency scratch to 32 MiB.
	if n > 8192 {
		return false
	}
	hits := 0
	for i := range 64 {
		if squaredEuclidean(p.points[i*n/64], p.points[((i*37+13)%64)*n/64]) <= eps2 {
			hits++
		}
	}
	if hits < 4 {
		return false
	}
	stride := (n + knnTile - 1) / knnTile
	edges := make([]uint64, n*stride)
	parallelBands(n, n*p.groups, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := edges[i*stride : (i+1)*stride]
			_, m.core[i] = p.radiusCandidates(p.points[i], m.cfg.eps, eps2, row, nil, m.cfg.minSamples)
		}
	})
	unseen := make([]uint64, stride)
	for i := range unseen {
		unseen[i] = 0x1111111111111111
	}
	id := 0
	var stack []int
	for i := range labels {
		if labels[i] >= 0 || !m.core[i] {
			continue
		}
		stack = append(stack, i)
		labels[i] = id
		// The root may remain in unseen until its first visit. Its self edge
		// is always present, so skip that one duplicate push.
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			for t, word := range edges[cur*stride : (cur+1)*stride] {
				fresh := word & unseen[t]
				if fresh == 0 {
					continue
				}
				for ; fresh != 0; fresh &= fresh - 1 {
					j := p.order[t*knnTile+bits.TrailingZeros64(fresh)/4]
					if squaredEuclidean(p.points[cur], p.points[j]) > eps2 {
						continue
					}
					unseen[t] &^= fresh & -fresh
					labels[j] = id
					if j != cur && m.core[j] {
						stack = append(stack, j)
					}
				}
			}
		}
		id++
	}
	return true
}

// Queries are rows from the index, so the scaled coordinates are bounded.
// As in nearest, expand by both encoding errors before exact verification.
// With left > 0, retain the conservative mask in a fresh row and stop once
// core status is established. With left == 0, reuse scratch and return all
// exact neighbors, reading only the tiles overwritten by this query.
func (p *packedKNN) radiusCandidates(q []float64, eps, eps2 float64, row []uint64, dst []int, left int) ([]int, bool) {
	var scratch [32]knnWord
	codes := scratch[:p.groups]
	norm, pos, margin, _ := p.encodeQuery(q, codes)
	radius := eps*p.scale*(1+pruneSlack) + pruneSlack
	outer := radius + margin
	upper := int32(min(outer*outer, float64(math.MaxInt32))) - norm
	lo := p.start[p.bin(pos-radius)] / knnTile
	hi := (p.start[p.bin(pos+radius)+1] + knnTile - 1) / knnTile
	knnScoreMasks(row[lo:hi], p.codes[lo*knnTile*p.groups:], codes, p.norms[lo*knnTile:], upper)
	if remaining := len(p.order) % knnTile; remaining != 0 {
		row[len(row)-1] &= (uint64(1) << (4 * remaining)) - 1
	}
	for t := lo; t < hi; t++ {
		for mask := row[t] & 0x1111111111111111; mask != 0; mask &= mask - 1 {
			j := p.order[t*knnTile+bits.TrailingZeros64(mask)/4]
			if squaredEuclidean(q, p.points[j]) <= eps2 {
				if left == 0 {
					dst = append(dst, j)
					continue
				}
				left--
				if left == 0 {
					return nil, true
				}
			}
		}
	}
	return dst, false
}
