package classic

import (
	"math"
	"slices"
	"testing"
)

func TestCARTPartitionPreservesColumnOrder(t *testing.T) {
	x := [][]float64{{8, 3}, {1, 7}, {3, 6}, {2, 5}, {math.NaN(), 4}, {2, 2}, {6, 0}, {-1, 1}}
	for _, threshold := range []float64{-2, 2, 9} {
		builder := cartBuilder{x: x}
		builder.initColumns(len(x), len(x[0]))
		const start, end = 1, 7
		// Every column describes the same node. The boundary entries belong
		// to other nodes and must survive the partition.
		builder.cols[0] = []int{0, 7, 1, 3, 5, 2, 4, 6}
		builder.cols[1] = []int{0, 7, 5, 4, 3, 2, 1, 6}
		var expected [][]int
		var mid int
		for _, column := range builder.cols {
			var left, right []int
			for _, id := range column[start:end] {
				if x[id][0] <= threshold {
					left = append(left, id)
				} else {
					right = append(right, id)
				}
			}
			mid = start + len(left)
			want := slices.Clone(column)
			copy(want[start:mid], left)
			copy(want[mid:end], right)
			expected = append(expected, want)
		}
		if got := builder.partition(start, end, 0, threshold, false); got != mid {
			t.Fatalf("threshold %v: boundary %d, want %d", threshold, got, mid)
		}
		for f, want := range expected {
			if got := builder.cols[f]; !slices.Equal(got, want) {
				t.Fatalf("threshold %v feature %d: order %v, want %v", threshold, f, got, want)
			}
		}
	}
}
