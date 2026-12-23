//go:build darwin && cgo

package main

import (
	"context"
	"io"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestPlannedMetalEngineUsesDefaultPoolAndOptInQ8(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	memory := plannerFixture(t)
	for _, kvType := range []string{"f16", "q8", "q8q4"} {
		q8 := kvType != "f16"
		user := settings{parallel: 1, batchSize: 64, slotContext: 32, warmup: true}
		if q8 {
			user.planning.q8KV, user.planning.q4Values = true, kvType == "q8q4"
			user.userSet = map[string]bool{"kv-type": true}
		}
		plan, err := MakePlan(planningHost(32), memory, nil, user)
		if err != nil {
			t.Fatal(err)
		}
		if plan.PoolBytes == 0 {
			t.Fatalf("no shared pool for %s: %+v", kvType, plan)
		}
		engine, err := openPlannedEngine(raw, user, startupPlan{Plan: plan, Host: planningHost(32)})
		if err != nil {
			t.Fatal(err)
		}
		if got := engine.scheduler.Metrics(); got != (gpu.BatchMetrics{}) {
			engine.close(false)
			t.Fatalf("warmup leaked into serving metrics: %+v", got)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		stream, err := engine.Submit(ctx, gpu.BatchRequest{Prompt: []int{1, 3, 5}, MaxNew: 2})
		if err != nil {
			cancel()
			engine.close(false)
			t.Fatal(err)
		}
		var generated int
		for {
			if _, err := stream.Next(ctx); err != nil {
				if err != io.EOF {
					cancel()
					engine.close(false)
					t.Fatal(err)
				}
				break
			}
			generated++
		}
		cancel()
		engine.close(false)
		if engine.context != 32 || generated != 2 {
			t.Fatalf("planned engine chose context %d and %d tokens", engine.context, generated)
		}
	}
}

// --kv-type q8 must reach the decoder: the planned pool stores Q8 pages,
// which change the logits of a binary16 pool with the same plan.
func TestPlannedDecoderStoresQ8Pages(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires argument-buffer Metal KV")
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	memory := plannerFixture(t)
	logits := func(q8 bool) []float32 {
		t.Helper()
		user := settings{parallel: 2, batchSize: 64, slotContext: 64}
		if q8 {
			user.planning.q8KV = true
			user.userSet = map[string]bool{"kv-type": true}
		}
		plan, err := MakePlan(planningHost(32), memory, nil, user)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := openPlannedDecoder(raw, user, plan, false)
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		seq := dec.NewSequence()
		prompt := make([]int32, 40)
		for i := range prompt {
			prompt[i] = int32(1 + i%7)
		}
		if _, err := dec.(gpudecode.BatchedLlamaPrefiller).Prefill([]gpudecode.BatchSequence{seq}, [][]int32{prompt}); err != nil {
			t.Fatal(err)
		}
		value, err := dec.Logits([]gpudecode.BatchSequence{seq}, []int32{3})
		if err != nil {
			t.Fatal(err)
		}
		defer value.Free()
		out := make([]float32, value.Rows()*value.Cols())
		if err := value.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	f16, q8 := logits(false), logits(true)
	if slices.Equal(f16, q8) {
		t.Fatal("--kv-type q8 left the pool in binary16")
	}
	var worst float64
	for i := range f16 {
		worst = max(worst, math.Abs(float64(f16[i]-q8[i])))
	}
	if worst > 0.5 {
		t.Fatalf("Q8 pages moved a logit by %g", worst)
	}
}

func TestZeroCacheRAMSlot(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, tc := range []struct {
		name  string
		slots int
		reuse bool
		paged bool
	}{
		{"single", 1, true, false},
		{"batched", 2, true, false},
		{"disabled", 2, false, false},
		{"unified", 2, true, true},
		{"unified-disabled", 2, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := []string{"-m", "fixture", "--cache-ram", "0", "--spec-type", "none"}
			if tc.paged {
				if !(metal.Backend{}).PagedF16KVAvailable() {
					t.Skip("requires paged Metal KV")
				}
				args = append(args, "--kv-unified")
			} else {
				args = append(args, "--no-kv-unified")
			}
			if !tc.reuse {
				args = append(args, "--no-cache-prompt")
			}
			cfg, err := parseSettings(args, io.Discard, noEnvironment)
			if err != nil {
				t.Fatal(err)
			}
			plan := Plan{Capacity: tc.slots, MaxContext: 32, TokenBudget: 32, PrefillChunk: 32, Speculation: gpu.SpeculativeOff}
			if tc.paged {
				plan.PoolBytes = 1 << 20
			}
			engine, err := openPlannedEngine(raw, cfg, startupPlan{Plan: plan, Host: planningHost(32)})
			if err != nil {
				t.Fatal(err)
			}
			defer engine.close(false)
			// A batched decoder retains the final logit row for an exact
			// replay. Both single and batched decoders can extend live KV.
			for i, prompt := range [][]int{{1, 3, 5}, {1, 3, 5, 7}, {1, 3, 5, 7}} {
				stream, err := engine.scheduler.Submit(t.Context(), gpu.BatchRequest{Prompt: prompt, MaxNew: 1})
				if err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(t.Context()); err != io.EOF {
					t.Fatalf("finish: %v", err)
				}
				want := 0
				if i == 1 && tc.reuse {
					want = 3
				} else if i == 2 && tc.reuse && tc.slots > 1 {
					want = len(prompt)
				}
				if got := stream.CachedPromptTokens(); got != want {
					t.Fatalf("request %d reused %d tokens, want %d", i, got, want)
				}
			}
		})
	}
}
