//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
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

func TestMaskedSamplingDistinguishesRoundedAndUnchangedTies(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	values := []float32{1, 1, 0, 1, 1, 0}
	buf, err := NewDeviceBufferF32(values)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	gather := make([]float32, 3)
	if err := buf.GatherF32Into([]uint32{4, 2, 0}, gather); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gather, []float32{1, 0, 1}) {
		t.Fatalf("gathered %v, want [1 0 1]", gather)
	}
	draws := []gpudecode.MaskedSampleDraw{
		{Row: 0, Patches: []gpudecode.LogitPatch{{ID: 1, Score: 1 + 1e-9}}},
		{Row: 1, Patches: []gpudecode.LogitPatch{{ID: 2, Score: 0.25 + 1e-9}}},
	}
	results := make([]gpudecode.MaskedSampleResult, len(draws))
	if err := buf.SampleMaskedRowsInto(3, []uint32{7, 7}, draws, results); err != nil {
		t.Fatal(err)
	}
	if results[0].Token != -1 || results[1].Token != 0 {
		t.Fatalf("draw results %v, want a fallback for the rounded tie and token 0 for the exact tie", results)
	}
	raw := make([]float32, len(values))
	if err := buf.DownloadF32(raw); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(raw, values) {
		t.Fatalf("patching changed raw logits: %v", raw)
	}
}

func TestMaskedArgmaxAcrossPartitions(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, width := range []int{4095, 4096, 4097, 248320, 262145} {
		const rows = 5
		stride := (width + 31) / 32
		values := make([]float32, rows*width)
		masks := make([]uint32, rows*stride)
		allow := func(row, id int, value float32) {
			masks[row*stride+id/32] |= 1 << (id % 32)
			values[row*width+id] = value
		}
		// An earlier token in a later workgroup must win an equal-score tie.
		allow(0, 257, 7)
		allow(0, 512, 7)
		allow(0, width-1, 7)
		values[0] = 100
		allow(1, width-1, -1)
		allow(1, 1, -2)
		// Leave row two empty. An eligible negative infinity still beats an empty partition.
		allow(3, 256, float32(math.Inf(-1)))
		allow(4, 0, 1)
		allow(4, width-1, float32(math.Inf(1)))
		b, err := NewDeviceBufferF32(values)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]int32, rows)
		err = b.MaskedArgmaxRowsInto(width, masks, got)
		b.Release()
		if err != nil {
			t.Fatal(err)
		}
		want := []int32{257, int32(width - 1), -1, 256, int32(width - 1)}
		if !slices.Equal(got, want) {
			t.Fatalf("width %d: got %v, want %v", width, got, want)
		}
	}
}
