package strided

import "testing"

func TestOverlap(t *testing.T) {
	a := make([]float64, 8)
	b := make([]float64, 8)
	for _, tc := range []struct {
		x, y []float64
		want bool
	}{
		{a, a, true},
		{a, b, false},
		{a[:4], a[4:], false},
		{a[:5], a[4:], true},
		{a[5:6], a[1:7], true},
		{nil, a, false},
		{a[1:1], a, false},
	} {
		if Overlap(tc.x, tc.y) != tc.want || Overlap(tc.y, tc.x) != tc.want {
			t.Fatalf("overlap of lengths %d and %d, want %t", len(tc.x), len(tc.y), tc.want)
		}
	}
	x := make([]float32, 4)
	if !OverlapF32(x[:2], x[1:]) || OverlapF32(x[:2], x[2:]) {
		t.Fatal("float32 overlap")
	}
}
