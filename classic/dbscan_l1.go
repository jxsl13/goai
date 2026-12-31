package classic

import (
	"math"
	"math/bits"
	"slices"
)

// A signed sum of coordinates changes by at most their L1 distance.
// Order by that projection in integer space so each query needs just one
// span of tiles. The signs point from one extreme row to the other.
func newManhattanRadius(x [][]float64, eps float64) radiusSearch {
	n, d := len(x), len(x[0])
	if d < 6 || d > 256 {
		return nil
	}
	axis, center, scale, ok := knnEncodingRange(x, 1)
	if !ok || !knnVariesWithinBins(x, axis, center[axis], scale, (n+255)/256) {
		return nil
	}
	low, high := x[0], x[0]
	for _, r := range x {
		if r[axis] < low[axis] {
			low = r
		}
		if r[axis] > high[axis] {
			high = r
		}
	}
	codes := make([]byte, n*d)
	pos := make([]int, n)
	order := make([]int, n)
	var maxErr float64
	for i, r := range x {
		order[i] = i
		var err float64
		for j, v := range r {
			b, e := knnByte((v - center[j]) * scale)
			codes[i*d+j] = b
			err += math.Abs(e)
			if high[j] >= low[j] {
				pos[i] += int(b)
			} else {
				pos[i] -= int(b)
			}
		}
		maxErr = max(maxErr, err)
	}
	// Both endpoints are indexed. Include their encoding residuals
	// and slack for rounding, then verify every survivor in float64.
	bound := (eps*scale + 2*maxErr + 1) * (1 + pruneSlack)
	if !(bound < 65535) {
		return nil
	}
	limit := int(bound)
	slices.SortFunc(order, func(i, j int) int { return pos[i] - pos[j] })
	first, last := make([]int, n), make([]int, n)
	lo, hi := 0, 0
	for _, i := range order {
		for pos[order[lo]] < pos[i]-limit {
			lo++
		}
		for hi < n && pos[order[hi]] <= pos[i]+limit {
			hi++
		}
		first[i], last[i] = lo/knnTile, (hi+knnTile-1)/knnTile
	}
	score := manhattanTiles(codes, order, d, uint64(limit))
	return func(i int, masks []uint64, dst []int) []int {
		start := first[i]
		span := masks[start:last[i]]
		score(i, start, span)
		for t, word := range span {
			for mask := word & 0x1111111111111111; mask != 0; mask &= mask - 1 {
				idx := (start+t)*knnTile + bits.TrailingZeros64(mask)/4
				if idx < n {
					j := order[idx]
					if knnDist(x[i], x[j], KNNManhattan) <= eps {
						dst = append(dst, j)
					}
				}
			}
		}
		return dst
	}
}
