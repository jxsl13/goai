//go:build darwin && cgo

package main

import (
	"math"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Use the released 40-layer checkpoint so the test exercises the actual
// 8-of-256 dispatch, including the former 256-row crossover.
func TestMLXQwen36ExpertPrefill(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN36_35B")
	if path == "" || !metal.Available() || metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro timestamps and GOAI_TEST_MLX_QWEN36_35B")
	}
	raw, err := openMLXCheckpoint(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(mlxReportPrompt())
	if len(ids) != 508 {
		t.Fatalf("got %d input tokens, want 508", len(ids))
	}
	d, err := gpu.NewMetalFromGGUF(raw, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	for _, n := range []int{31, 32, 74, 128} {
		_, p, err := d.ProfileMetalStepN(ids[:n], 0, 2048)
		if err != nil {
			t.Fatal(err)
		}
		grouped, indexed := 0, 0
		for _, event := range p.Events {
			switch event.Label {
			case "moe.grouped_mm":
				grouped++
			case "moe.gate_up":
				indexed++
			}
		}
		// Only the final query reaches the last expert layer.
		wantGrouped, wantIndexed := 3*39, 1
		if n < 32 {
			wantGrouped, wantIndexed = 0, 40
		}
		if p.OmittedOverflow != 0 || grouped != wantGrouped || indexed != wantIndexed {
			t.Errorf("%d rows: grouped=%d indexed=%d overflow=%d", n, grouped, indexed, p.OmittedOverflow)
		}
	}
	// Wider commands exceed the profiling recorder's 2048 events.
	// Check ordinary logits against the MLX winners in the performance notes.
	for _, tc := range []struct{ n, winner int }{{32, 3470}, {74, 11}, {128, 271}, {255, 3790}, {256, 28051}} {
		y, err := d.StepNLast(ids[:tc.n], 0)
		if err != nil {
			t.Fatal(err)
		}
		best := 0
		for i, v := range y {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%d rows: nonfinite logit %d", tc.n, i)
			}
			if v > y[best] {
				best = i
			}
		}
		if best != tc.winner {
			t.Errorf("%d rows: winner %d, want %d", tc.n, best, tc.winner)
		}
	}
}
