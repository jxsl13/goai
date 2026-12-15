package gpu

import (
	"errors"
	"slices"
	"testing"
)

type maskUploadProbe struct {
	buffer
	values  []float32
	uploads int
	fail    bool
}

func (p *maskUploadProbe) UploadF32(values []float32) error {
	p.uploads++
	if p.fail {
		return errors.New("mask upload failed")
	}
	p.values = append(p.values[:0], values...)
	return nil
}

func TestLoRAMaskReuse(t *testing.T) {
	var first, second maskUploadProbe
	l := &metalLoRA{
		defaults: []float32{0, 0},
		maxR:     2,
		scratch:  [1]growBuffer{{b: &maskUploadProbe{}, n: 4}},
		masks: []*loraMask{
			{r: 2, widths: []int{1, 1}, buf: growBuffer{b: &first, n: 4}},
			{r: 1, widths: []int{0, 1}, buf: growBuffer{b: &second, n: 2}},
		},
	}
	b := &batchedMetalDecoder{model: &Decoder{}, lora: l, paged: &metalPagedKV{}, slots: []*metalBatchSequence{
		{lora: []float32{1, 0}}, {lora: []float32{0, -.5}}, {},
	}}
	upload := func(states ...uint32) {
		t.Helper()
		if err := b.uploadLoRA(states); err != nil {
			t.Fatal(err)
		}
	}
	upload(0, 0, 1, 0)
	upload(0, 1, 1, 1)
	if first.uploads != 1 || second.uploads != 1 || !slices.Equal(first.values, []float32{1, 0, 0, -.5}) {
		t.Fatalf("stable batch: %d and %d uploads, values %v", first.uploads, second.uploads, first.values)
	}
	upload(1, 2, 0, 2)
	if !slices.Equal(first.values, []float32{0, -.5, 1, 0}) || !slices.Equal(second.values, []float32{-.5, 0}) {
		t.Fatal("row order ignored")
	}
	upload(2, 0)
	if l.active || l.masks[0].active || l.masks[1].active {
		t.Fatal("base row retained an adapter")
	}
	upload(0, 3)
	if !l.masks[0].active || l.masks[1].active {
		t.Fatal("wrong active groups after shrinking")
	}
	second.fail = true
	if err := b.uploadLoRA([]uint32{1, 4}); err == nil {
		t.Fatal("missed upload failure")
	}
	second.fail = false
	upload(1, 4)
	if !slices.Equal(second.values, []float32{-.5}) {
		t.Fatal("failed upload counted as a cache hit")
	}
}
