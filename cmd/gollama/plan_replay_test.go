package main

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestPlanPromptReplayBudget(t *testing.T) {
	m := plannerFixture(t)
	m.StatePerStream = 62 << 20
	m.TrainedContext = 262144
	m.MergedExpertRow = 64 << 10
	cfg := settings{parallel: 8, batchSize: 512, cachePrompt: true, cacheRAMMiB: 8192, speculative: gpu.SpeculativeOff}
	cfg.planning.replayMLX4 = true
	host := planningHost(32)
	check := func(c settings, want int64) Plan {
		t.Helper()
		p, err := MakePlan(host, m, nil, c)
		if err != nil {
			t.Fatal(err)
		}
		if p.replayBudget != want {
			t.Fatalf("reserved %d bytes, want %d", p.replayBudget, want)
		}
		return p
	}
	const reserve = 8 * 62 << 20
	p := check(cfg, reserve)
	if !p.shareReplayKV || p.Capacity != 8 || p.MaxContext != m.TrainedContext {
		t.Fatal("lost slots or context on an ample host")
	}
	fixed := cfg
	fixed.totalContext = 8192
	if got := check(fixed, reserve); got.shareReplayKV || got.MaxContext != 8192 || got.PoolTokens != 8192 {
		t.Fatalf("changed explicit pool: %+v", got)
	}
	for _, change := range []func(*settings){
		func(c *settings) { c.cachePrompt = false },
		func(c *settings) { c.cacheRAMMiB = 256 },
		func(c *settings) { c.userSet = map[string]bool{"ctx-checkpoints": true} },
		func(c *settings) { c.planning.replayMLX4 = false },
		func(c *settings) { c.parallel = 4 },
		func(c *settings) { c.parallel = 16 },
	} {
		c := cfg
		change(&c)
		check(c, 0)
	}
	probe, err := calibrationProbePlan(p, m, cfg, 20*gib)
	if err != nil || probe.replayBudget != 0 || probe.shareReplayKV {
		t.Fatalf("calibration retained replay reservation: %v, %d", err, probe.replayBudget)
	}
}

func TestPromptReplayFitsExplicitContext(t *testing.T) {
	m := plannerFixture(t)
	m.StatePerStream = 62 << 20
	m.TrainedContext = 262144
	req := gpu.MetalMemoryRequest{Paged: true, Slots: 8, Context: 8192, PoolTokens: 8192, ScratchRows: 512}
	minimum, err := m.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	const reserve = 8 * 62 << 20
	cfg := settings{cacheRAMMiB: 8192}
	req.Budget = minimum + reserve - 1
	if got, _, n := reservePromptReplays(m, cfg, req); n != 0 || got.Budget != req.Budget {
		t.Fatal("accepted a one-byte shortfall")
	}
	req.Budget++
	if got, fit, n := reservePromptReplays(m, cfg, req); n != reserve || got.Budget != minimum || fit.Context != 8192 || fit.PoolTokens != 8192 {
		t.Fatalf("did not preserve exact fit: %+v %+v %d", got, fit, n)
	}
}

func TestPromptReplayProtectsAutomaticContext(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 262144
	m.MergedExpertRow = 64 << 10
	m.StatePerStream = 62 << 20
	for k := range m.KVPerToken {
		m.KVPerToken[k] = 20 << 10
	}
	cfg := settings{parallel: 8, batchSize: 512, cachePrompt: true, cacheRAMMiB: 8192, speculative: gpu.SpeculativeOff}
	cfg.planning.replayMLX4 = true
	host := planningHost(32)
	for _, available := range []int64{3 * gib, 5 * gib} {
		host.HostAvailable = available
		cfg.cachePrompt = false
		base, err := MakePlan(host, m, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		cfg.cachePrompt = true
		got, err := MakePlan(host, m, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("available=%d context=%d -> %d replay=%d", available, base.MaxContext, got.MaxContext, got.replayBudget)
		if (got.replayBudget > 0) != (available == 5*gib) || got.MaxContext < base.MaxContext-base.MaxContext/10 || got.PoolBytes < base.PoolBytes-base.PoolBytes/10 {
			t.Fatalf("available %d base %+v revised %+v", available, base, got)
		}
		if got.replayBudget > 0 {
			cfg.planning.fitContext = base.MaxContext
			protected, err := MakePlan(host, m, nil, cfg)
			if err != nil || protected.replayBudget != 0 || protected.MaxContext != base.MaxContext {
				t.Fatalf("lost minimum context: %+v %v", protected, err)
			}
		}
	}
}

func TestGroupedReplayLayout(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{
		"qwen35moe.block_count": uint32(40), "qwen35moe.embedding_length": uint32(2048),
		"qwen35moe.expert_feed_forward_length": uint32(512), "qwen35moe.expert_count": uint32(256),
		"qwen35moe.expert_used_count": uint32(8),
	}, Tensors: make(map[string]gguf.QuantTensor)}}
	for i := range 40 {
		for _, proj := range []string{"gate", "up", "down"} {
			raw.Tensors[fmt.Sprintf("blk.%d.ffn_%s_exps.weight", i, proj)] = gguf.QuantTensor{GGType: uint32(gguf.MLX4)}
		}
	}
	if !groupedReplayLayout(raw) {
		t.Fatal("missed resident MLX4 bank")
	}
	delete(raw.Tensors, "blk.39.ffn_down_exps.weight")
	if groupedReplayLayout(raw) {
		t.Fatal("accepted incomplete expert bank")
	}
}

func TestPlanDensePromptReplays(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{
		"general.architecture": "qwen35", "qwen35.block_count": uint32(32), "qwen35.embedding_length": uint32(4096),
	}, Tensors: make(map[string]gguf.QuantTensor)}}
	for i := range 32 {
		raw.Tensors[fmt.Sprintf("blk.%d.ffn_gate.weight", i)] = gguf.QuantTensor{GGType: uint32(gguf.MLX4)}
	}
	m := plannerFixture(t)
	m.TrainedContext = 262144
	m.StatePerStream = (50 << 20) + (256 << 10)
	cfg := settings{parallel: 16, batchSize: 512, cachePrompt: true, cacheRAMMiB: 8192, speculative: gpu.SpeculativeOff}
	cfg.planning.denseReplays = denseReplayLayout(raw)
	check := func(c settings, want int64) {
		t.Helper()
		p, err := MakePlan(planningHost(32), m, nil, c)
		if err != nil {
			t.Fatal(err)
		}
		if p.replayBudget != want || p.shareReplayKV != (want > 0) {
			t.Fatalf("budget %d, shared %v, want %d", p.replayBudget, p.shareReplayKV, want)
		}
	}
	check(cfg, 1608<<20)
	limited := cfg
	limited.ctxCheckpoints = 1
	check(limited, 804<<20)
	limited = cfg
	limited.cacheRAMMiB = 1607
	check(limited, 804<<20)
	limited.cacheRAMMiB = 1608
	check(limited, 1608<<20)
	for _, change := range []func(*settings){
		func(c *settings) { c.totalContext = 8192 },
		func(c *settings) { c.cacheRAMMiB = 803 },
		func(c *settings) { c.parallel = 17 },
		func(c *settings) { c.parallel = 5 },
	} {
		c := cfg
		change(&c)
		check(c, 0)
	}
	for name := range raw.Tensors {
		raw.Tensors[name] = gguf.QuantTensor{GGType: uint32(gguf.IQ4_XS)}
	}
	cfg.planning.denseReplays = denseReplayLayout(raw)
	check(cfg, 1608<<20)
	raw.Tensors["blk.31.ffn_gate.weight"] = gguf.QuantTensor{GGType: uint32(gguf.MLX4)}
	cfg.planning.denseReplays = denseReplayLayout(raw)
	check(cfg, 0)
	delete(raw.Tensors, "blk.31.ffn_gate.weight")
	cfg.planning.denseReplays = denseReplayLayout(raw)
	check(cfg, 0)
}

func TestDenseReplayTargetLayers(t *testing.T) {
	for _, tc := range []struct {
		layers, width int
	}{{24, 1024}, {24, 2048}, {32, 2560}, {32, 4096}} {
		t.Run(fmt.Sprint(tc.width), func(t *testing.T) {
			meta := map[string]any{"general.architecture": "qwen35", "qwen35.embedding_length": uint32(tc.width), "qwen35.block_count": uint32(tc.layers)}
			gates := make(map[string]gguf.QuantTensor)
			for i := range tc.layers {
				gates[fmt.Sprintf("blk.%d.ffn_gate.weight", i)] = gguf.QuantTensor{GGType: uint32(gguf.Q4_K)}
			}
			raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: meta, Tensors: gates}}
			if !denseReplayLayout(raw) {
				t.Fatal("missing generation-only Q4_K layout")
			}
			meta["qwen35.block_count"] = uint32(tc.layers + 1)
			if denseReplayLayout(raw) {
				t.Fatal("ignored an undeclared layer")
			}
			meta["qwen35.nextn_predict_layers"] = uint32(1)
			if !denseReplayLayout(raw) {
				t.Fatal("counted draft as a generation layer")
			}
			for _, bad := range []any{int32(-1), uint32(tc.layers + 1), "1", uint32(2)} {
				meta["qwen35.nextn_predict_layers"] = bad
				if denseReplayLayout(raw) {
					t.Fatalf("accepted draft count %v", bad)
				}
			}
			meta["qwen35.nextn_predict_layers"] = uint32(1)
			delete(gates, fmt.Sprintf("blk.%d.ffn_gate.weight", tc.layers-1))
			if denseReplayLayout(raw) {
				t.Fatal("ignored missing final generation gate")
			}
		})
	}
}

func TestDenseMidpointBudget(t *testing.T) {
	m := plannerFixture(t)
	m.StatePerStream = 20201472 // Qwen3.5 0.8B
	cfg := settings{parallel: 16, batchSize: 512, cachePrompt: true, speculative: gpu.SpeculativeOff}
	cfg.planning.denseReplays = true
	for _, tc := range []struct{ cacheMiB, checkpoints, depth int }{
		{925, 3, 3}, {924, 3, 2}, {8192, 2, 2}, {8192, 1, 1}, {-1, 32, 3}, {616, 3, 1}, {308, 3, 0},
	} {
		cfg.cacheRAMMiB = tc.cacheMiB
		cfg.ctxCheckpoints = tc.checkpoints
		p, err := MakePlan(planningHost(32), m, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if want := int64(16*tc.depth) * m.StatePerStream; p.replayBudget != want {
			t.Fatalf("%+v: got %d bytes, want %d", tc, p.replayBudget, want)
		}
	}
}
