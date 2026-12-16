//go:build darwin && cgo

package gpu

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Exercise mixed batches with independent decode rows, a fresh prompt,
// short appends and an append crossing a KV page boundary.
func TestQwen35MixedStep(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const limit = 320
	raw := batchPrefixFixture(t, "qwen35", limit)
	d, err := NewBatchedMetalFromGGUF(raw, 8, limit, WithMetalKVPoolTokens(8*limit))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	b := d.(*batchedMetalDecoder)
	if !b.canMix(2, 32) {
		t.Fatal("missing mixed Qwen support")
	}
	var combined, serial []gpudecode.BatchSequence
	for range 4 {
		x, y := d.NewSequence(), d.NewSequence()
		defer x.Release()
		defer y.Release()
		combined = append(combined, x)
		serial = append(serial, y)
	}
	// Place nonadjacent slots in a different order than their physical IDs.
	combined[0], combined[3] = combined[3], combined[0]
	// Two decode rows and a second two-token span add four rows to n.
	// Cover every three-tile width and cross successive KV pages.
	for step, n := range []int{28, 28, 28, 2, 1, 27, 8, 13, 14, 15, 16, 17, 18, 19, 20} {
		groups := [][]int32{{int32(1 + step)}, {int32(2 + step)}, make([]int32, n), {3, 5}}
		for i := range groups[2] {
			groups[2][i] = int32(4 + i%23)
		}
		greedy := step%2 == 1
		next, got, err := b.mixedStep(combined, groups, 2, greedy)
		if err != nil {
			t.Fatal(err)
		}
		if err := cacheBatchPrompts(b, serial[2:], groups[2:]); err != nil {
			t.Fatal(err)
		}
		tokens := []int32{groups[0][0], groups[1][0]}
		if greedy {
			want, err := d.Decode(serial[:2], tokens)
			if err != nil || !slices.Equal(next, want) {
				t.Fatalf("step %d: greedy %v, want %v: %v", step, next, want, err)
			}
		} else {
			want, err := d.Logits(serial[:2], tokens)
			if err != nil {
				t.Fatal(err)
			}
			checkMixedLogits(t, got, want)
			got.Free()
			want.Free()
		}
		for i, seq := range combined {
			if seq.Len() != serial[i].Len() {
				t.Fatalf("step %d row %d length %d, want %d", step, i, seq.Len(), serial[i].Len())
			}
		}
		// The next decode reads both the advanced convolution history and KV.
		follow := []int32{11, 13, 17, 19}
		a, err := d.Logits(combined, follow)
		if err != nil {
			t.Fatal(err)
		}
		c, err := d.Logits(serial, follow)
		if err != nil {
			t.Fatal(err)
		}
		checkMixedLogits(t, a, c)
		a.Free()
		c.Free()
	}
}

func TestQwen35MixedLimits(t *testing.T) {
	b := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{}}, paged: &metalPagedKV{}}
	for _, tc := range []struct {
		decode, total int
		want          bool
	}{
		{0, 8, false}, {4, 4, false}, {4, 8, true}, {15, 16, true}, {1, 17, true}, {16, 17, true}, {8, 24, true}, {1, 25, true}, {16, 32, true}, {17, 32, false}, {1, 33, false},
	} {
		if got := b.canMix(tc.decode, tc.total); got != tc.want {
			t.Errorf("%d decode rows of %d: canMix=%t want %t", tc.decode, tc.total, got, tc.want)
		}
	}
	b.model.moe = true
	if b.canMix(4, 8) {
		t.Fatal("mixed a routed model")
	}
	b.model.moe = false
	b.mtp = &metalBatchMTP{}
	if b.canMix(4, 8) {
		t.Fatal("mixed an MTP batch")
	}
	b.mtp = nil
	b.paged = nil
	if b.canMix(4, 8) {
		t.Fatal("mixed a contiguous recurrent batch")
	}
}
