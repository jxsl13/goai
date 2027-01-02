//go:build !arm64 || purego || race

package classic

import "math"

// A short posting-list candidate often shares the leading coordinate.
// Finish the two small tails in feature order without branching on
// which of two randomly interleaved streams provides the next value.
func knnShortCost(x, y csrRow, l1 bool) float64 {
	a, b := 1, 1
	first := x.vals[0] - y.vals[0]
	sum := first * first
	if l1 {
		sum = math.Abs(first)
	}
	for a < len(x.cols) && b < len(y.cols) {
		i, j := x.cols[a], y.cols[b]
		v, w := math.Float64bits(x.vals[a]), math.Float64bits(y.vals[b])
		skipA, skipB := int64(j-i)>>63, int64(i-j)>>63
		a += 1 + int(skipA)
		b += 1 + int(skipB)
		delta := math.Float64frombits(v&^uint64(skipA)) - math.Float64frombits(w&^uint64(skipB))
		if l1 {
			sum += math.Abs(delta)
		} else {
			sum += delta * delta
		}
	}
	for _, v := range x.vals[a:] {
		if l1 {
			sum += math.Abs(v)
		} else {
			sum += v * v
		}
	}
	for _, v := range y.vals[b:] {
		if l1 {
			sum += math.Abs(v)
		} else {
			sum += v * v
		}
	}
	return sum
}
