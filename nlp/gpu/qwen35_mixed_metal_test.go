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
	t.Run("SingleDecode", func(t *testing.T) { checkQwen35MixedStep(t, 1, 29) })
	t.Run("Standard", func(t *testing.T) { checkQwen35MixedStep(t, 2, 28) })
	t.Run("Mapped", func(t *testing.T) { checkQwen35MixedStep(t, 16, 30) })
}

func checkQwen35MixedStep(t *testing.T, decode, chunk int) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const limit = 320
	raw := batchPrefixFixture(t, "qwen35", limit)
	slots := 2 * (decode + 2)
	d, err := NewBatchedMetalFromGGUF(raw, slots, limit, WithMetalKVPoolTokens(slots*limit))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	b := d.(*batchedMetalDecoder)
	if decode == 16 {
		// Select the wide scheduling policy with the small test checkpoint.
		b.shortPrefillTile = 64
	}
	if !b.canMix(decode, decode+chunk+2) {
		t.Fatal("missing mixed Qwen support")
	}
	var combined, serial []gpudecode.BatchSequence
	for range decode + 2 {
		x, y := d.NewSequence(), d.NewSequence()
		defer x.Release()
		defer y.Release()
		combined = append(combined, x)
		serial = append(serial, y)
	}
	// Place nonadjacent slots in a different order than their physical IDs.
	last := len(combined) - 1
	combined[0], combined[last] = combined[last], combined[0]
	tokens := make([]int32, decode)
	groups := make([][]int32, len(combined))
	for i := range tokens {
		groups[i] = tokens[i : i+1]
	}
	groups[decode+1] = []int32{3, 5}
	follow := make([]int32, len(combined))
	for i := range follow {
		follow[i] = int32(11 + 2*i)
	}
	for step, n := range []int{chunk, chunk, chunk, 2, 1, 27, 8, 13, 14, 15, 16, 17, 18, 19, 20} {
		for i := range tokens {
			tokens[i] = int32(1 + step + i)
		}
		groups[decode] = make([]int32, n)
		for i := range groups[decode] {
			groups[decode][i] = int32(4 + i%23)
		}
		greedy := step%2 == 1
		next, got, err := b.mixedStep(combined, groups, decode, greedy)
		if err != nil {
			t.Fatal(err)
		}
		if err := cacheBatchPrompts(b, serial[decode:], groups[decode:]); err != nil {
			t.Fatal(err)
		}
		if greedy {
			want, err := d.Decode(serial[:decode], tokens)
			if err != nil || !slices.Equal(next, want) {
				t.Fatalf("step %d: greedy %v, want %v: %v", step, next, want, err)
			}
		} else {
			want, err := d.Logits(serial[:decode], tokens)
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
	b.shortPrefillTile = 64
	for _, tc := range []struct {
		decode, total int
		want          bool
	}{
		{8, 33, false}, {9, 41, true}, {15, 46, true}, {16, 48, true},
		{16, 49, false}, {17, 48, false},
	} {
		if got := b.canMix(tc.decode, tc.total); got != tc.want {
			t.Errorf("mapped %+v: canMix=%t", tc, got)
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
