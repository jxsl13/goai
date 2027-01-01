package classic

import (
	"cmp"
	"math"
	"slices"
)

type lineCenter struct {
	value float64
	id    int
	// Positions certified for this center in the previous iteration.
	lo, hi int
}

type lineSum struct {
	sum   float64
	count int
}

// Sorted observations turn each nearest-center region into an interval.
// Only its newly covered ends need label writes. Sums still visit the
// original rows in order, even when the input is descending.
func lloydLine(x, centers [][]float64, labels []int, steps int) bool {
	n, k := len(x), len(centers)
	var largest float64
	for _, c := range centers {
		largest = max(largest, math.Abs(c[0]))
	}
	for _, row := range x {
		largest = max(largest, math.Abs(row[0]))
	}
	if !(largest <= 1e145) {
		return false
	}
	if k == 2 {
		lloydPair(x, centers, labels, steps)
		return true
	}
	order, ok := lineOrder(x, labels)
	if !ok {
		return false
	}
	if order == nil {
		order = make([]int, n)
		for i := range order {
			order[i] = i
		}
		if x[0][0] > x[n-1][0] {
			slices.Reverse(order)
		}
	}
	values := make([]float64, n)
	for i := range x {
		values[i] = x[i][0]
	}
	// Long runs of neighboring indices are common after sorting a
	// nearly ordered signal. Accumulate such runs in registers.
	runs := 0
	for i := 1; i < 64; i++ {
		if delta := order[i] - order[i-1]; delta == 1 || delta == -1 {
			runs++
		}
	}
	clear(labels)
	points := make([]lineCenter, k)
	for i := range points {
		points[i].id = i
	}
	sums := make([]lineSum, k)
	for iter := range steps {
		changed := lineAssign(values, order, points, centers, labels, largest)
		if !changed && iter > 0 {
			return true
		}
		clear(sums)
		if runs >= 48 {
			for i := 0; i < n; {
				label := labels[i]
				s := &sums[label]
				sum := s.sum
				start := i
				for ; i < n && labels[i] == label; i++ {
					sum += values[i]
				}
				s.sum = sum
				s.count += i - start
			}
		} else {
			for i, label := range labels {
				s := &sums[label]
				s.sum += values[i]
				s.count++
			}
		}
		moved := false
		for i, s := range sums {
			if s.count == 0 {
				continue
			}
			v := s.sum / float64(s.count)
			moved = moved || v != centers[i][0]
			centers[i][0] = v
		}
		if !moved {
			return true
		}
	}
	return true
}

func lineMark(order, labels []int, id int) bool {
	changed := false
	for _, i := range order {
		if labels[i] != id {
			labels[i] = id
			changed = true
		}
	}
	return changed
}

// Near a rounded boundary use the original score and first-minimum rule.
func lineAmbiguous(order []int, values []float64, centers [][]float64, labels []int) bool {
	changed := false
	for _, i := range order {
		best := 0
		score := math.Inf(1)
		for j, row := range centers {
			c := row[0]
			dot := float64(c * values[i])
			if s := float64(c*c) - 2*dot; s < score {
				best, score = j, s
			}
		}
		if labels[i] != best {
			changed = true
			labels[i] = best
		}
	}
	return changed
}

func lineCut(values []float64, order []int, target float64) int {
	lo, hi := 0, len(order)
	for lo < hi {
		mid := lo + (hi-lo)/2
		if values[order[mid]] < target {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}

// For two centers a direct pass costs less than building a permutation.
func lloydPair(x, centers [][]float64, labels []int, steps int) {
	values := make([]float64, len(x))
	for i, r := range x {
		values[i] = r[0]
	}
	a, b := centers[0][0], centers[1][0]
	for range steps {
		aa, bb := float64(a*a), float64(b*b)
		var sums [2]lineSum
		for i, v := range values {
			best := 0
			if bb-2*float64(b*v) < aa-2*float64(a*v) {
				best = 1
			}
			labels[i] = best
			s := &sums[best]
			s.count++
			s.sum += v
		}
		if sums[0].count > 0 {
			centers[0][0] = sums[0].sum / float64(sums[0].count)
		}
		if sums[1].count > 0 {
			centers[1][0] = sums[1].sum / float64(sums[1].count)
		}
		if centers[0][0] == a && centers[1][0] == b {
			return
		}
		a, b = centers[0][0], centers[1][0]
	}
}

func lineAssign(values []float64, order []int, points []lineCenter, centers [][]float64, labels []int, largest float64) bool {
	n, k := len(values), len(centers)
	for i, c := range points {
		points[i].value = centers[c.id][0]
		largest = max(largest, math.Abs(points[i].value))
	}
	// For |x|, |c| <= M, rounding c*c - 2*(x*c) costs less
	// than 8 machine epsilons times M². Reserve 128 epsilons for
	// both scores, the two products and computing the boundary itself.
	// The floor also absorbs subnormal product errors.
	slack := max(largest*largest, 1e-280) * 0x1p-45
	slices.SortFunc(points, func(a, b lineCenter) int {
		if a.value != b.value {
			return cmp.Compare(a.value, b.value)
		}
		return cmp.Compare(a.id, b.id)
	})
	changed := false
	start, cursor := 0, 0
	for i := 0; i < k; {
		c := &points[i]
		// Coincident centers have identical scores. Keep the first ID.
		next := i + 1
		for next < k && points[next].value == c.value {
			points[next].lo, points[next].hi = 0, 0
			next++
		}
		end, right := n, n
		if next < k {
			// The exact score gap across a boundary is 2*(b-a)
			// times distance to the midpoint. Beyond this guard the
			// adjacent rival and every center past it lose strictly.
			a, b := c.value, points[next].value
			mid, pad := (a+b)*.5, slack/(b-a)
			end = lineCut(values, order, mid-pad)
			right = end
			if right < n && values[order[right]] <= mid+pad {
				right = lineCut(values, order, math.Nextafter(mid+pad, math.Inf(1)))
			}
		}
		if start < end {
			if cursor < start && lineAmbiguous(order[cursor:start], values, centers, labels) {
				changed = true
			}
			if start < c.lo && lineMark(order[start:min(end, c.lo)], labels, c.id) {
				changed = true
			}
			if end > c.hi && lineMark(order[max(start, c.hi):end], labels, c.id) {
				changed = true
			}
			cursor = end
			c.lo, c.hi = start, end
		} else {
			c.lo, c.hi = 0, 0
		}
		start = right
		i = next
	}
	if cursor < n && lineAmbiguous(order[cursor:], values, centers, labels) {
		changed = true
	}
	return changed
}
