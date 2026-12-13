//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"
)

func TestMaskedLogprobsRows(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const width, capacity = 273, 3
	row := make([]float32, width)
	mask := make([]uint32, (width+31)/32)
	for id, value := range map[int]float32{34: 4, 192: 4, 66: 3, 184: 2, 272: 1} {
		row[id] = value
		mask[id/32] |= 1 << (id % 32)
	}
	row[0] = 100
	b, err := NewDeviceBufferF32(row)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	ids := make([]int32, capacity+1)
	scores := make([]float32, capacity+1)
	if err := b.MaskedLogprobsRowsInto(width, mask, []int32{capacity}, capacity, ids, scores); err != nil {
		t.Fatal(err)
	}
	want := []int32{34, 34, 192, 66}
	if !slices.Equal(ids, want) {
		t.Fatalf("scored token IDs %v, want %v", ids, want)
	}
	mass := math.Log(2 + math.Exp(-1) + math.Exp(-2) + math.Exp(-3))
	for i, score := range scores {
		expected := float64(row[ids[i]]) - 4 - mass
		if math.IsNaN(float64(score)) || math.Abs(float64(score)-expected) > 2e-6 {
			t.Errorf("logprob %d = %g, want %g", i, score, expected)
		}
	}
}

func TestMaskedArgmaxRows(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const width = 73
	rows := make([]float32, width*3)
	rows[0], rows[34], rows[66] = 100, 4, 4
	rows[width+64], rows[width+72] = 9, 10
	b, err := NewDeviceBufferF32(rows)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	mask := []uint32{0, 1 << 2, 1 << 2, 0, 0, 1 | (1 << 8), 0, 0, 0}
	got := make([]int32, 3)
	if err := b.MaskedArgmaxRowsInto(width, mask, got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []int32{34, 72, -1}) {
		t.Fatalf("masked argmax %v", got)
	}
}
