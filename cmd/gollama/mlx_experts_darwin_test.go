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
	ids := tok.Encode(mlxReportPrompt(8))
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
		grouped, indexed, joined := 0, 0, 0
		for _, event := range p.Events {
			switch event.Label {
			case "moe.grouped_mm":
				grouped++
			case "moe.joined.gate":
				joined++
			case "moe.gate_up":
				indexed++
			}
		}
		// Only the final query reaches the last expert layer.
		wantGrouped, wantIndexed := 3*39, 0
		if n < 32 {
			wantGrouped, wantIndexed = 0, 39
		}
		if p.OmittedOverflow != 0 || grouped != wantGrouped || indexed != wantIndexed || joined != 1 {
			t.Errorf("%d rows: grouped=%d indexed=%d joined=%d overflow=%d", n, grouped, indexed, joined, p.OmittedOverflow)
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

	// Continue the 256-token prefill with a teacher-forced decode row.
	y, profile, err := d.ProfileMetalStep(ids[256], 256, 2048)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	for _, event := range profile.Events {
		counts[event.Label]++
	}
	for _, label := range []string{"moe.packed_router", "moe.joined.gate", "moe.joined.down", "moe.scalar", "moe.combine"} {
		if counts[label] != 40 {
			t.Errorf("%s: got %d events, want 40", label, counts[label])
		}
	}
	for i, v := range y {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("nonfinite decode logit %d", i)
		}
	}
}

// The oMLX server and GoAI first differed at outputs 39 and 44.
// Replay the complete histories checked against the bundled MLX-LM
// model with floating parameters widened to FP32 (docs/perf-notes-omlx.md).
func TestMLXQwen36ReportParity(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN36_35B")
	if path == "" || !metal.Available() || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN36_35B")
	}
	checkMLXReports(t, path,
		mlxReportCase{
			blocks: 3, tokens: 198,
			digest: "9247ea22ee84c58720228d72e0d50a592f813bba5e7a66c89bbe8107dcc589fe",
			want: []int{
				271, 248068, 198, 90700, 8340, 25, 271, 16,
				13, 220, 2972, 1847, 7355, 279, 5396, 64700,
				198, 262, 348, 256, 9237, 5524, 25, 24491,
				6522, 3790, 28051, 6265, 11, 30801, 11, 12266,
				30459, 13, 198, 262, 348, 256, 2791, 12076,
				25, 15859, 2820, 11, 9403, 854, 11, 5640,
				5821, 11, 1324, 314, 6522, 20406, 13, 198,
				262, 348, 256, 5411, 25, 23024, 1330, 10964,
			},
		},
		mlxReportCase{
			blocks: 40, tokens: 2492,
			digest: "7fccc0b0ef91edb6def445e53c1d3ce2c0cc9d63f251217a67955e667f46e813",
			want: []int{
				271, 248068, 198, 90700, 8340, 25, 271, 16,
				13, 220, 2972, 1847, 7355, 279, 5396, 64700,
				198, 262, 348, 256, 561, 1156, 5529, 264,
				1414, 421, 369, 7309, 56127, 13, 1049, 42151,
				279, 1788, 13901, 883, 264, 328, 1525, 3782,
				6522, 3790, 1, 1599, 2942, 13, 198, 262,
				348, 256, 5141, 1928, 303, 279, 1414, 25,
				198, 285, 348, 256, 10080, 25, 24491, 6522,
			},
		},
	)
}
