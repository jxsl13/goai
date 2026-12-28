//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestBatchedQwen35StreamedExperts(t *testing.T) {
	for _, slots := range []int{16, 9} {
		t.Run(fmt.Sprint(slots), func(t *testing.T) {
			testBatchedQwen35Metal(t, testutil.WriteQwen35MoEGGUF, []int{1, 2}, WithMetalExpertStream(slots), WithMetalKVPoolTokens(128))
		})
	}
}

func TestStreamedExpertsKeepTokens(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, 256); err != nil {
		t.Fatal(err)
	}
	long := make([]int, 36)
	for i := range long {
		long[i] = (7*i + 3) % 64
	}
	for _, mode := range []SpeculativeMode{SpeculativeOff, SpeculativeMTP} {
		run := func(slots int) ([][]int, BatchMetrics) {
			t.Helper()
			options := []MetalBatchOption{WithMetalExpertStream(slots)}
			if mode == SpeculativeOff {
				options = append(options, WithMetalKVPoolTokens(256))
			}
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 64, options...)
			if err != nil {
				t.Fatal(err)
			}
			s, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: mode, PrefillChunk: 32, TokenBudget: 32})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			defer s.Close()
			var out [][]int
			for _, prompt := range [][]int{{3, 17, 42, 5}, long, {9}} {
				stream, err := s.Submit(context.Background(), BatchRequest{Prompt: prompt, MaxNew: 8})
				if err != nil {
					t.Fatal(err)
				}
				var tokens []int
				for range 8 {
					token, err := stream.Next(context.Background())
					if err != nil {
						t.Fatal(err)
					}
					tokens = append(tokens, token)
				}
				out = append(out, tokens)
			}
			return out, s.Metrics()
		}
		want, whole := run(0)
		if whole.Experts.Misses != 0 {
			t.Fatalf("a complete model reports reads: %+v", whole.Experts)
		}
		got, metrics := run(9)
		if !slices.EqualFunc(got, want, slices.Equal) {
			t.Fatalf("mode %v: %v, want %v", mode, got, want)
		}
		if e := metrics.Experts; e.Hits == 0 || e.Misses == 0 || e.BytesRead == 0 || e.ReadWait == 0 {
			t.Fatalf("mode %v: %+v", mode, e)
		}
	}
}

func TestStreamExpertsMemory(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	whole, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	size, experts := whole.ExpertSlotBytes()
	var all int64
	for i := range testutil.Qwen35Fixture.Layers {
		for _, part := range []string{"gate", "up", "down"} {
			all += int64(len(raw.Tensors[fmt.Sprintf("blk.%d.ffn_%s_exps.weight", i, part)].Data))
		}
	}
	if experts != 16 || size*16 != all {
		t.Fatalf("%d experts of %d bytes, want 16 of %d", experts, size, all/16)
	}
	half, err := whole.StreamExperts(8)
	if err != nil {
		t.Fatal(err)
	}
	if saved := whole.Weights - half.Weights; saved != 8*size {
		t.Errorf("eight slots save %d bytes, want %d", saved, 8*size)
	}
	// Mapped banks also hold the rest of their first and last page.
	if saved := whole.MetalWeights - half.MetalWeights; saved < 8*size || saved > 8*size+12*32<<10 {
		t.Errorf("eight slots save %d Metal bytes, want about %d", saved, 8*size)
	}
	if half.ScratchPerRow <= whole.ScratchPerRow || half.MergedExpertRow == 0 || half.MergedExpertRow != whole.MergedExpertRow {
		t.Errorf("scratch %d after %d, merged row %d", half.ScratchPerRow, whole.ScratchPerRow, half.MergedExpertRow)
	}
	if profiled, err := ProfileGGUF(raw, WithMetalExpertStream(8)); err != nil || profiled.MetalWeights != half.MetalWeights {
		t.Errorf("profile with the option: %d, %v, want %d", profiled.MetalWeights, err, half.MetalWeights)
	}
	// A single incompatible layer rules out merging the whole pass.
	const name = "blk.1.ffn_gate_exps.weight"
	gate := raw.Tensors[name]
	changed := gate
	changed.GGType = uint32(gguf.Q8_0)
	raw.Tensors[name] = changed
	incompatible := whole
	incompatible.routed = routedExperts(raw, testutil.Qwen35Fixture.Layers, whole.routed.topK)
	raw.Tensors[name] = gate
	if profile, err := incompatible.StreamExperts(8); err != nil || profile.MergedExpertRow != 0 {
		t.Fatalf("incompatible streamed banks: merged row %d, %v", profile.MergedExpertRow, err)
	}
	for _, slots := range []int{-1, 1, 17} {
		if _, err := whole.StreamExperts(slots); err == nil {
			t.Errorf("accepted %d slots", slots)
		}
	}
	if _, err := ProfileGGUF(raw, WithMetalExpertStream(8), WithMetalCPUExperts([]int{0})); err == nil {
		t.Error("accepted experts on the CPU as well")
	}
	dense, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer dense.Close()
	if _, err := ProfileGGUF(dense, WithMetalExpertStream(8)); err == nil {
		t.Error("accepted a dense model")
	}
}

func TestStreamExpertsQ8MergeBudget(t *testing.T) {
	// Only the layout metadata is needed for this planning decision.
	tensors := make(map[string]gguf.QuantTensor)
	for _, part := range []string{"gate", "up", "down"} {
		tensors["blk.0.ffn_"+part+"_exps.weight"] = gguf.QuantTensor{GGType: uint32(gguf.Q8_0), Shape: []int{16, 256, 256}, Data: make([]byte, 16*256*256/32*34)}
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: tensors}}
	m := ModelMemory{routed: routedExperts(raw, 1, 4), MergedExpertRow: mergedExpertRowBytes(256, 256, 16, 4)}
	for _, slots := range []int{8, 16} {
		got, err := m.StreamExperts(slots)
		if err != nil {
			t.Fatal(err)
		}
		if (got.MergedExpertRow > 0) != (slots < 16) {
			t.Errorf("%d slots: merge budget %d", slots, got.MergedExpertRow)
		}
	}
}
