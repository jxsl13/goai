package classic

import (
	"math"
	"slices"
	"sync"
)

// Uniform classification needs the set of neighbors, independent of order.
// For large neighborhoods, partition a distance buffer once per query.
// Limit the buffer to eight times the space of the usual k-element heap.
// Weighted votes and regression retain their original summation order.
func newKNNClassifierSearch(x [][]float64, cfg knnConfig) knnIndex {
	if cfg.weights == KNNUniform && cfg.k >= 12 && len(x) > ballLeafSize && len(x[0]) == 1 {
		if search := newLineSearch(x, cfg, true); search != nil {
			return knnIndex{search: search}
		}
	}
	if cfg.weights != KNNUniform || cfg.k < 128 || cfg.k < (len(x)+7)/8 {
		return newKNNSearch(x, cfg)
	}
	if search := newBinaryKNNSearch(x, cfg); search != nil {
		return knnIndex{search: search}
	}
	fallback := sync.OnceValue(func() *ballTree { return buildBallTree(x, ballMetricOf(cfg.metric)) })
	return knnIndex{search: func(q []float64, s *knnScratch) []neighbour {
		s.h.reset(len(x))
		candidates := s.h.items[:len(x)]
		for i, row := range x {
			dist := knnDist(row, q, cfg.metric)
			if math.IsNaN(dist) {
				return fallback().kNNInto(q, cfg.k, &s.h)
			}
			candidates[i] = neighbour{dist, i}
		}
		partitionNeighbors(candidates, cfg.k)
		return candidates[:cfg.k]
	}}
}

// Put the first k neighbors under (distance, index) order in a[:k].
// Limit total partition work on skewed input, then sort the remainder.
func partitionNeighbors(a []neighbour, k int) {
	budget := 3 * len(a)
	for k > 0 && k < len(a) {
		budget -= len(a)
		if len(a) <= 24 || budget < 0 {
			slices.SortFunc(a, compareNeighbors)
			return
		}
		first, pivot, last := a[0], a[len(a)/2], a[len(a)-1]
		if worseThan(first, last) {
			first, last = last, first
		}
		if worseThan(first, pivot) {
			pivot = first
		} else if worseThan(pivot, last) {
			pivot = last
		}
		left, right := 0, len(a)-1
		for left <= right {
			for worseThan(pivot, a[left]) {
				left++
			}
			for worseThan(a[right], pivot) {
				right--
			}
			if left <= right {
				a[left], a[right] = a[right], a[left]
				left++
				right--
			}
		}
		switch {
		case k <= right:
			a = a[:right+1]
		case k > left:
			a = a[left:]
			k -= left
		default:
			return
		}
	}
}
