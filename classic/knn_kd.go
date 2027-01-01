package classic

import (
	"math"
	"runtime"
	"slices"
	"sync"
)

// Keep low-dimensional leaves contiguous so scanning a leaf doesn't
// chase a different training-row pointer for each candidate.
const kdLeaf = 16

// Concrete array widths avoid padding every point to five features.
// The compiler can fold the length tests in the unrolled distance sums.
type kdVector interface {
	[2]float64 | [3]float64 | [4]float64 | [5]float64
}
type kdPoint[V kdVector] struct {
	v  V
	id int
}

// A nil child is a leaf. Its points occupy the corresponding side
// of the parent's slice, so leaves need no separate allocation.
type kdNode struct {
	split       float64
	axis        int
	left, right *kdNode
	mid         int
}

func newKDSearch(x [][]float64, cfg knnConfig) knnSearch {
	n, d := len(x), len(x[0])
	if d == 1 && n > ballLeafSize {
		return newLineSearch(x, cfg, false)
	}
	if n < 128 || cfg.k > 64 {
		return nil
	}
	switch d {
	case 2:
		return kdSearchFor[[2]float64](x, cfg)
	case 3:
		return kdSearchFor[[3]float64](x, cfg)
	case 4:
		return kdSearchFor[[4]float64](x, cfg)
	case 5:
		return kdSearchFor[[5]float64](x, cfg)
	}
	return nil
}

func kdSearchFor[V kdVector](x [][]float64, cfg knnConfig) knnSearch {
	n := len(x)
	pts := make([]kdPoint[V], n)
	var lo, hi V
	for i, v := range x[0] {
		lo[i] = v
	}
	hi = lo
	for i, r := range x {
		pts[i].id = i
		for j, v := range r {
			if !(-math.MaxFloat64 <= v && v <= math.MaxFloat64) {
				return nil
			}
			pts[i].v[j] = v
			if v < lo[j] {
				lo[j] = v
			}
			if v > hi[j] {
				hi[j] = v
			}
		}
	}
	root := buildKD(pts, lo, hi, runtime.GOMAXPROCS(0), 0)
	fallback := sync.OnceValue(func() *ballTree { return newBallTree(x, ballMetricOf(cfg.metric), true) })
	return func(row []float64, s *knnScratch) []neighbour {
		if slices.ContainsFunc(row, math.IsNaN) {
			return fallback().kNNInto(row, cfg.k, &s.h)
		}
		query := kdQuery[V]{heap: &s.h, limit: math.Inf(1), l1: cfg.metric == KNNManhattan}
		for i, v := range row {
			query.point[i] = v
		}
		s.h.reset(cfg.k)
		query.search(root, pts)
		if cfg.k <= kdSorted {
			return s.h.items
		}
		return s.h.ranked()
	}
}

func buildKD[V kdVector](points []kdPoint[V], lo, hi V, workers, depth int) *kdNode {
	// Bound construction on skewed inputs. Scanning a larger leaf is exact.
	if len(points) <= kdLeaf || depth >= 48 {
		return nil
	}
	// Try the longest side of the inherited cell. A skewed partition
	// triggers a retry with tight bounds on the actual points.
	var axis, mid int
	var split float64
	for attempt := 0; ; attempt++ {
		axis = 0
		for j := 1; j < len(lo); j++ {
			if hi[j]-lo[j] > hi[axis]-lo[axis] {
				axis = j
			}
		}
		if hi[axis] == lo[axis] {
			return nil
		}
		split = lo[axis]*.5 + hi[axis]*.5
		if split <= lo[axis] || split > hi[axis] {
			split = hi[axis]
		}
		mid = 0
		end := len(points)
		for mid < end {
			if points[mid].v[axis] < split {
				mid++
				continue
			}
			end--
			points[mid], points[end] = points[end], points[mid]
		}
		if attempt != 0 || min(mid, len(points)-mid) >= len(points)/8 {
			break
		}
		lo, hi = points[0].v, points[0].v
		for i := 1; i < len(points); i++ {
			for j := range len(lo) {
				v := points[i].v[j]
				if v < lo[j] {
					lo[j] = v
				}
				if v > hi[j] {
					hi[j] = v
				}
			}
		}
	}
	node := &kdNode{axis: axis, split: split, mid: mid}
	leftHi, rightLo := hi, lo
	leftHi[axis], rightLo[axis] = split, split
	if workers > 1 && len(points) >= 2048 {
		var wg sync.WaitGroup
		wg.Go(func() { node.left = buildKD(points[:mid], lo, leftHi, workers/2, depth+1) })
		node.right = buildKD(points[mid:], rightLo, hi, workers-workers/2, depth+1)
		wg.Wait()
	} else {
		node.left = buildKD(points[:mid], lo, leftHi, 1, depth+1)
		node.right = buildKD(points[mid:], rightLo, hi, 1, depth+1)
	}
	return node
}

const kdSorted = 12

type kdQuery[V kdVector] struct {
	point, delta V
	heap         *knnHeap
	limit        float64
	l1           bool
}

// For small k the few shifts needed for sorted insertion are cheaper
// than restoring a heap and sorting it at the end of every query.
func (s *kdQuery[V]) add(d float64, id int) {
	h := s.heap
	if !s.l1 {
		d = math.Sqrt(d)
	}
	v := neighbour{d, id}
	var worst float64
	if h.k <= kdSorted {
		if len(h.items) < h.k {
			h.items = append(h.items, v)
		} else if !worseThan(h.items[h.k-1], v) {
			return
		}
		pos := len(h.items) - 1
		for pos > 0 && worseThan(h.items[pos-1], v) {
			h.items[pos] = h.items[pos-1]
			pos--
		}
		h.items[pos] = v
		if len(h.items) < h.k {
			return
		}
		worst = h.items[h.k-1].dist
	} else {
		if !h.consider(v) || !h.full() {
			return
		}
		worst = h.worst()
	}
	if s.l1 {
		s.limit = worst
	} else {
		// Different squares can round to the same Euclidean distance.
		// Keep the full rounding interval eligible for index tie breaks.
		next := math.Nextafter(worst, math.Inf(1))
		s.limit = next * next
	}
}

func (s *kdQuery[V]) search(node *kdNode, points []kdPoint[V]) {
	q := s.point
	if node == nil {
		if s.l1 {
			for i := range points {
				p := &points[i]
				dist := math.Abs(q[0]-p.v[0]) + math.Abs(q[1]-p.v[1])
				if j := 2; j < len(q) {
					dist += math.Abs(q[j] - p.v[j])
				}
				if j := 3; j < len(q) {
					dist += math.Abs(q[j] - p.v[j])
				}
				if j := 4; j < len(q) {
					dist += math.Abs(q[j] - p.v[j])
				}
				if dist <= s.limit {
					s.add(dist, p.id)
				}
			}
		} else {
			for i := range points {
				p := &points[i]
				a, b := q[0]-p.v[0], q[1]-p.v[1]
				sq := float64(a * a)
				sq += b * b
				if j := 2; j < len(q) {
					v := q[j] - p.v[j]
					sq += v * v
				}
				if j := 3; j < len(q) {
					v := q[j] - p.v[j]
					sq += v * v
				}
				if j := 4; j < len(q) {
					v := q[j] - p.v[j]
					sq += v * v
				}
				if sq <= s.limit {
					s.add(sq, p.id)
				}
			}
		}
		return
	}
	near, far := node.left, node.right
	nearPts, farPts := points[:node.mid], points[node.mid:]
	axis := node.axis
	gap := q[axis] - node.split
	if gap >= 0 {
		near, far = far, near
		nearPts, farPts = farPts, nearPts
	}
	s.search(near, nearPts)
	// The far cell changes only this coordinate's lower bound.
	// Sum in feature order and visit equality for index tie-breaking.
	if !s.l1 && gap*gap > s.limit {
		return
	}
	if s.l1 && math.Abs(gap) > s.limit {
		return
	}
	prev := s.delta[axis]
	s.delta[axis] = math.Abs(gap)
	delta := s.delta
	var lower float64
	if s.l1 {
		lower = delta[0] + delta[1]
		if j := 2; j < len(delta) {
			lower += delta[j]
		}
		if j := 3; j < len(delta) {
			lower += delta[j]
		}
		if j := 4; j < len(delta) {
			lower += delta[j]
		}
	} else {
		lower = float64(delta[0] * delta[0])
		lower += delta[1] * delta[1]
		if j := 2; j < len(delta) {
			lower += delta[j] * delta[j]
		}
		if j := 3; j < len(delta) {
			lower += delta[j] * delta[j]
		}
		if j := 4; j < len(delta) {
			lower += delta[j] * delta[j]
		}
	}
	if lower <= s.limit {
		s.search(far, farPts)
	}
	s.delta[axis] = prev
}
