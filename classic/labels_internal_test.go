package classic

import (
	"math"
	"slices"
	"testing"
)

func TestEncodeLabelsSpans(t *testing.T) {
	full := make([]int, 256)
	for i := range full {
		full[i] = math.MaxInt - i
	}
	for _, y := range [][]int{nil, {0}, {-1, 4, 0, -1}, {math.MinInt, math.MinInt + 255, math.MinInt + 1}, {math.MinInt, math.MaxInt, 0, -1, math.MaxInt}, full} {
		want := slices.Clone(y)
		slices.Sort(want)
		want = slices.Compact(want)
		classes, idx := encodeLabels(y)
		if !slices.Equal(classes, want) || len(idx) != len(y) {
			t.Fatalf("classes %v want %v", classes, want)
		}
		for i, c := range idx {
			if classes[c] != y[i] {
				t.Fatalf("index %d mismatch", i)
			}
		}
	}
}

func TestGaussianNBGlobalVariance(t *testing.T) {
	for _, d := range []int{1, 20, 127} {
		x, y := spatialData(513, d)
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		var largest float64
		for j := range d {
			var mean, sum float64
			for _, row := range x {
				mean += row[j]
			}
			mean /= float64(len(x))
			for _, row := range x {
				diff := row[j] - mean
				sum += diff * diff
			}
			largest = max(largest, sum/float64(len(x)))
		}
		if m.Epsilon() != largest*m.cfg.varSmoothing {
			t.Fatal("smoothing changed")
		}
	}
}
