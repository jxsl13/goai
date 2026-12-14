//go:build darwin && cgo

package gpu

import (
	"errors"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

func TestMetalPositionerReservesUncomputedContext(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 512, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	for _, tc := range []struct {
		name         string
		pool         int
		wantPressure bool
	}{
		{name: "paged", pool: 576, wantPressure: true},
		{name: "contiguous"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decoder, err := NewBatchedMetalFromGGUF(raw, 2, 512, WithMetalKVPoolTokens(tc.pool))
			if err != nil {
				t.Fatal(err)
			}
			defer decoder.Close()
			positioner := decoder.(gpudecode.Positioner)
			first, second := decoder.NewSequence(), decoder.NewSequence()
			if first == nil || second == nil {
				t.Fatal("could not reserve the calibration slots")
			}
			defer first.Release()
			defer second.Release()
			if err := positioner.AdvanceUncomputed(first, 384); err != nil || first.Len() != 384 {
				t.Fatalf("advance first slot: position %d, error %v", first.Len(), err)
			}
			if err := positioner.AdvanceUncomputed(first, 400); err == nil {
				t.Fatal("positioner accepted a non-fresh slot")
			}
			if err := positioner.AdvanceUncomputed(second, 513); err == nil {
				t.Fatal("positioner accepted an out-of-range position")
			}
			if tc.wantPressure {
				if err := positioner.AdvanceUncomputed(second, 384); !errors.Is(err, errMetalKVPoolExhausted) || second.Len() != 0 {
					t.Fatalf("invalid result after page pressure: position %d, error %v", second.Len(), err)
				}
			}
			if err := positioner.AdvanceUncomputed(second, 64); err != nil {
				t.Fatal(err)
			}
			if next, err := decoder.Decode([]gpudecode.BatchSequence{first, second}, []int32{7, 7}); err != nil || len(next) != 2 {
				t.Fatalf("decode after synthetic positioning: %v, %v", next, err)
			}
			if first.Len() != 385 || second.Len() != 65 {
				t.Fatalf("decoded positions = %d and %d", first.Len(), second.Len())
			}
		})
	}
}
