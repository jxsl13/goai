//go:build darwin && cgo

package metal

import (
	"slices"
	"testing"
)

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
