//go:build darwin && cgo

package main

import (
	"context"
	"io"
	"testing"
	"time"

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
	for _, q8 := range []bool{false, true} {
		user := settings{parallel: 1, batchSize: 64, slotContext: 32, warmup: true}
		if q8 {
			user.planning.q8KV = true
			user.userSet = map[string]bool{"kv-type": true}
		}
		plan, err := MakePlan(planningHost(32), memory, nil, user)
		if err != nil {
			t.Fatal(err)
		}
		if (plan.PoolBytes > 0) == q8 {
			t.Fatalf("unexpected pool for Q8=%t: %+v", q8, plan)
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
