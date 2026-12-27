//go:build darwin && cgo

package gpu

import (
	"errors"
	"testing"
	"time"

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

func TestMetalCalibrationMeasuresDecodeAndMixedPrompt(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 1200, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 1200, WithMetalKVPoolTokens(1600))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	const cacheBytes = 128 << 20
	_, originalLimit := (metal.Backend{}).DecodeWeightCacheMemory()
	metal.SetWeightCacheGB(float64(cacheBytes) / 1e9)
	t.Cleanup(func() { metal.SetWeightCacheGB(float64(originalLimit) / 1e9) })
	// Exercise the full native grid, including the final weight-cache probe.
	// Deadline behavior is tested separately using a controlled clock.
	cal, err := Calibrate(t.Context(), dec, CalibrationConfig{
		Capacity: 2, Budget: time.Hour, Tokens: []int32{7}, WeightCacheBudget: cacheBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(cal.Decode) != 3 || len(cal.Prompt) == 0 || cal.Prompt[0].Mixed <= 0 ||
		cal.Decode[0].Estimated || cal.Decode[1].Estimated || cal.Decode[2].Estimated ||
		cal.WeightCache == nil || cal.WeightCache.Bytes <= 0 || cal.WeightCache.Bytes > cacheBytes {
		t.Fatalf("calibration failed to measure native probes: %+v", cal)
	}
	if cal.WeightCache.Uncached != cal.Prompt[0].Prefill {
		t.Fatalf("cache comparison repeated the standalone probe: %v vs %v", cal.WeightCache.Uncached, cal.Prompt[0].Prefill)
	}
	first, second := dec.NewSequence(), dec.NewSequence()
	if first == nil || second == nil {
		t.Fatal("calibration retained live sequences")
	}
	defer first.Release()
	defer second.Release()
	t.Logf("elapsed=%s before=%d%% after=%d%% provisional=%t decode=%+v prompt=%+v cache=%+v",
		cal.Duration, cal.GPUUtilizationBefore, cal.GPUUtilizationAfter, cal.Provisional, cal.Decode, cal.Prompt, cal.WeightCache)
}

type countedKVBuffer struct {
	buffer
	released *int
}

func (b countedKVBuffer) Release() {
	*b.released++
	b.buffer.Release()
}

func TestMetalKVGrowthPausesAndRollsBackIncompleteExtent(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	const contextSize = 2240
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: contextSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	batch, err := NewBatchedMetalFromGGUF(raw, 1, contextSize, WithMetalKVPoolTokens(contextSize))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	b := batch.(*batchedMetalDecoder)
	p := b.paged
	seed := len(p.refs)
	warn := true
	p.growthPaused = func() bool { return warn }
	s := b.NewSequence()
	defer s.Release()
	afterSeed := seed*metalKVPageTokens + 1
	if err := b.AdvanceUncomputed(s, afterSeed); !errors.Is(err, errMetalKVGrowthPaused) || s.Len() != 0 || len(p.refs) != seed {
		t.Fatalf("growth under warning: err=%v context=%d pages=%d", err, s.Len(), len(p.refs))
	}

	var allocs, releases int
	alloc := p.alloc
	p.alloc = func(size, part int) (buffer, error) {
		raw, err := alloc(size, part)
		if err != nil {
			return nil, err
		}
		allocs++
		warn = true
		return countedKVBuffer{raw, &releases}, nil
	}
	warn = false
	if err := b.AdvanceUncomputed(s, afterSeed); !errors.Is(err, errMetalKVGrowthPaused) || s.Len() != 0 || len(p.refs) != seed ||
		allocs != 1 || releases != 1 || len(p.slabs[0]) != 2 {
		t.Fatalf("interrupted extent: err=%v context=%d pages=%d allocations=%d releases=%d slabs=%d",
			err, s.Len(), len(p.refs), allocs, releases, len(p.slabs[0])/2)
	}
	warn = false
	p.alloc = alloc
	if err := b.AdvanceUncomputed(s, afterSeed); err != nil || len(p.refs) != 70 || len(p.slabs[0]) != 4 {
		t.Fatalf("growth after recovery: err=%v pages=%d slabs=%d", err, len(p.refs), len(p.slabs[0])/2)
	}
	warn = true
	if next, err := b.Decode([]gpudecode.BatchSequence{s}, []int32{7}); err != nil || len(next) != 1 {
		t.Fatalf("committed pages unusable under warning: %v, %v", next, err)
	}
}

func TestMetalCalibrationRejectsOversizedPointBeforeGrowth(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	const contextSize = 2240
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: contextSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, contextSize, WithMetalKVPoolTokens(contextSize))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	seed := len(b.paged.refs)
	active := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
	for _, seq := range active {
		if seq == nil {
			t.Fatal("could not reserve a calibration slot")
		}
		defer seq.Release()
	}
	position := seed*metalKVPageTokens + 1
	if err := b.prepareCalibrationPositions(active, position, calibrationSteps); !errors.Is(err, errMetalKVPoolExhausted) ||
		len(b.paged.refs) != seed || active[0].Len() != 0 || active[1].Len() != 0 {
		t.Fatalf("oversized calibration mutated the pool: %v, %d pages, positions %d/%d",
			err, len(b.paged.refs), active[0].Len(), active[1].Len())
	}
	if err := b.prepareCalibrationPositions(active, 512, calibrationSteps); err != nil ||
		active[0].Len() != 512 || active[1].Len() != 512 {
		t.Fatalf("an eligible point failed after rejection: %v", err)
	}
}

func TestMetalCalibrationFitsPointsToPool(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	const slots, contextSize = 4, 2048
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: contextSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	// At 512 tokens per slot the short point needs to move. At
	// 1024 tokens per slot the long point can still measure a slope.
	for _, tc := range []struct {
		name string
		pool int
	}{{"short", slots * 512}, {"long", slots * 1024}} {
		t.Run(tc.name, func(t *testing.T) {
			dec, err := NewBatchedMetalFromGGUF(raw, slots, contextSize, WithMetalKVPoolTokens(tc.pool))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			// Keep the Metal decoder and its real page reservations. A slow
			// runner must not turn a pool-size test into a deadline test.
			clock := time.Unix(0, 0)
			now := func() time.Time {
				clock = clock.Add(time.Millisecond)
				return clock
			}
			cal, err := calibrate(t.Context(), dec, CalibrationConfig{Capacity: slots, Budget: 10 * time.Second}, now)
			if err != nil {
				t.Fatal(err)
			}
			want := tc.pool - slots*(calibrationSteps-calibrationMid)
			for _, sample := range cal.Decode {
				if sample.Streams == slots && sample.KVTokens == want && !sample.Estimated && sample.Step > 0 {
					return
				}
			}
			t.Fatalf("missing measured four-stream point at %d KV tokens: %+v", want, cal.Decode)
		})
	}
}
