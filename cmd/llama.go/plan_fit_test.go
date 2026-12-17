package main

import (
	"fmt"
	"maps"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp/gpu"
)

func fitModel(t testing.TB) gpu.ModelMemory {
	t.Helper()
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := gpu.ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	m.TrainedContext = 262144
	m.Weights = 2061 * gib / 100
	m.MetalWeights = m.Weights
	m.StatePerStream = 60 << 20
	m.ScratchPerRow = 128 << 10
	m.KVPerToken = maps.Clone(m.KVPerToken)
	scale := (20 << 10) / m.KVBytes(false)
	for storage, v := range m.KVPerToken {
		m.KVPerToken[storage] = v * scale
	}
	return m
}

func BenchmarkFindPlanMemory(b *testing.B) {
	m := fitModel(b)
	for _, tc := range []struct {
		name    string
		slots   int
		budget  int64
		wantFit bool
	}{
		{"fits", 16, 24 * gib, true}, {"tight", 64, 22 * gib, true}, {"short", 16, 19 * gib, false}, {"short512", 512, 19 * gib, false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_, _, err := findPlanMemory(m, settings{}, tc.budget, tc.slots, 512, true)
				if (err == nil) != tc.wantFit {
					b.Fatalf("unexpected fit: %v", err)
				}
			}
		})
	}
}

func TestPlanShortfallIncludesMinimumContext(t *testing.T) {
	m := fitModel(t)
	for _, paged := range []bool{false, true} {
		for _, minimum := range []int{4096, 32768} {
			cfg := settings{}
			if minimum != 4096 {
				cfg.planning.fitContext = minimum
			}
			req := planMemoryRequest(m, cfg, 0, 1, 1, paged)
			req.Context = minimum
			required, err := minimumMetalBudget(m, req)
			if err != nil {
				t.Fatal(err)
			}
			budget := m.Weights - gib
			_, _, err = findPlanMemory(m, cfg, budget, 16, 512, paged)
			want := fmt.Sprintf("%.2f more GiB", float64(required-budget)/float64(gib))
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("paged=%v minimum=%d want %s, got %v", paged, minimum, want, err)
			}
		}
	}
}

// Compare the optimized search to the original priority order, including
// the nonmonotone case where slots divide a fixed contiguous context.
func TestPlanSearchMatchesExhaustiveFit(t *testing.T) {
	m := fitModel(t)
	for _, cfg := range []settings{
		{}, {parallel: 17}, {slotContext: 8192}, {totalContext: 32771},
		{userSet: map[string]bool{"ubatch-size": true}},
		{microBatch: 512, userSet: map[string]bool{"ubatch-size": true}},
		{planning: plannerSettings{vision: visionMemory{fixed: 128 << 20, kv: 20480, scratch: 4096}}},
	} {
		for _, paged := range []bool{false, true} {
			for _, extra := range []int64{0, 260, 271, 290, 320, 350, 400, 480, 600, 760, 944, 1024, 1200, 1550, 2048} {
				budget := m.Weights + (extra << 20)
				const slots = 17
				got, capacity, err := findPlanMemory(m, cfg, budget, slots, 512, paged)
				var want gpu.MetalMemoryRequest
				var limit gpu.MetalMemoryCapacity
				var fitErr error
			scan:
				for rows := 512; rows > 0; rows /= 2 {
					for count := slots; count >= max(1, cfg.parallel); count-- {
						req := planMemoryRequest(m, cfg, budget, count, rows, paged)
						want, limit, fitErr = cfg.planning.vision.fit(m, req, 4096)
						if fitErr == nil {
							break scan
						}
					}
					if cfg.microBatch > 0 {
						break
					}
				}
				if (err == nil) != (fitErr == nil) || err == nil && (got != want || capacity != limit) {
					t.Fatalf("paged=%v extra=%d MiB parallel=%d total=%d slot=%d: got %+v %+v %v, want %+v %+v %v", paged, extra, cfg.parallel, cfg.totalContext, cfg.slotContext, got, capacity, err, want, limit, fitErr)
				}
			}
		}
	}
}
