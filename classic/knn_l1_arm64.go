//go:build !purego

package classic

import (
	"math"
	"math/bits"
	"sync"
)

//go:noescape
func knnL1Masks(dst *uint64, codes, q *byte, d, tiles int, limit uint64)

// Interleave 16 points per feature so UABAL can accumulate an entire
// tile in parallel. At 256 features the largest sum is 65280, within uint16.
func newManhattanSearch(x [][]float64, cfg knnConfig) knnSearch {
	if cfg.metric != KNNManhattan || len(x) < 256 || cfg.k > 64 {
		return nil
	}
	d := len(x[0])
	if d < 6 || d > 256 {
		return nil
	}
	axis, center, scale, ok := knnEncodingRange(x, 1)
	if !ok || !knnVariesWithinBins(x, axis, center[axis], scale, (len(x)+255)/256) {
		return nil
	}
	tiles := (len(x) + knnTile - 1) / knnTile
	codes := make([]byte, tiles*knnTile*d)
	var maxErr float64
	for i, row := range x {
		start := i/knnTile*knnTile*d + i%knnTile
		var residual float64
		for j, v := range row {
			code, r := knnByte((v - center[j]) * scale)
			codes[start+j*knnTile] = code
			residual += math.Abs(r)
		}
		maxErr = max(maxErr, residual)
	}
	fallback := sync.OnceValue(func() *ballTree { return newBallTree(x, ballL1, true) })
	return func(q []float64, s *knnScratch) []neighbour {
		var query [256]byte
		margin := maxErr
		for j, v := range q {
			z := (v - center[j]) * scale
			if !(math.Abs(z) <= 1<<20) {
				return fallback().kNNInto(q, cfg.k, &s.h)
			}
			code, r := knnByte(z)
			query[j] = code
			margin += math.Abs(r)
		}
		h := &s.h
		h.reset(cfg.k)
		seed := (cfg.k + knnTile - 1) / knnTile
		for i, row := range x[:seed*knnTile] {
			h.consider(neighbour{knnDist(q, row, KNNManhattan), i})
		}
		var masks [8]uint64
		for tile := seed; tile < tiles; tile += len(masks) {
			// Triangle inequality bounds the integer distance by the scaled
			// true distance plus both encoding errors (including clipping).
			// Allow for rounding in centering, scaling and summation.
			bound := (h.worst()*scale + margin + 1) * (1 + pruneSlack)
			n := min(len(masks), tiles-tile)
			knnL1Masks(&masks[0], &codes[tile*knnTile*d], &query[0], d, n, uint64(min(65535, bound)))
			for j, mask := range masks[:n] {
				for mask != 0 {
					lane := bits.TrailingZeros64(mask) / 4
					mask &^= uint64(15) << (lane * 4)
					i := (tile+j)*knnTile + lane
					if i < len(x) {
						h.consider(neighbour{knnDist(q, x[i], KNNManhattan), i})
					}
				}
			}
		}
		return h.ranked()
	}
}

func manhattanTiles(codes []byte, order []int, d int, limit uint64) func(int, int, []uint64) {
	tiles := (len(order) + knnTile - 1) / knnTile
	packed := make([]byte, tiles*knnTile*d)
	for k, i := range order {
		start := k/knnTile*knnTile*d + k%knnTile
		for j, b := range codes[i*d : (i+1)*d] {
			packed[start+j*knnTile] = b
		}
	}
	return func(i, start int, masks []uint64) {
		knnL1Masks(&masks[0], &packed[start*knnTile*d], &codes[i*d], d, len(masks), limit)
	}
}
