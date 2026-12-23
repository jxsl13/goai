package main

import (
	"context"
	"errors"
	"image"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/tensor"
)

type submitFunc func(gpu.BatchRequest) (serve.Stream, error)

func (f submitFunc) Submit(_ context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	return f(req)
}

// A shared engine receives the projected rows between the two text parts,
// and the projector is free again while it generates.
func TestMediaJoinsSharedEngine(t *testing.T) {
	rows, grid := tensor.New(tensor.F32, tensor.Shape{4, 8}), image.Pt(2, 2)
	var got gpu.BatchRequest
	refused := errors.New("refused")
	engine := mediaEngine{slot: make(chan struct{}, 1), context: 16}
	engine.encodeImage = func(*backend.Context, image.Image) (gpu.PromptMedia, error) {
		if len(engine.slot) != 1 {
			t.Error("projection runs without the slot")
		}
		return gpu.PromptMedia{Rows: rows, Grid: grid}, nil
	}
	engine.shared = submitFunc(func(req gpu.BatchRequest) (serve.Stream, error) {
		if len(engine.slot) != 0 {
			t.Error("the projector stays busy during generation")
		}
		got = req
		return nil, refused
	})
	req := serve.ImageRequest{Suffix: []int{4, 5}}
	req.Prompt, req.MaxNew = []int{1, 2, 3}, 7
	if _, err := engine.SubmitImage(t.Context(), req); !errors.Is(err, refused) {
		t.Fatal(err)
	}
	if !slices.Equal(got.Prompt, []int{1, 2, 3, 4, 5}) || got.MaxNew != 7 || len(got.Media) != 1 ||
		got.Media[0] != (gpu.PromptMedia{At: 3, Rows: rows, Grid: grid}) {
		t.Fatalf("shared engine received %+v", got)
	}
	if !slices.Equal(req.Prompt, []int{1, 2, 3}) {
		t.Fatal("the caller's prompt changed")
	}
	engine.context = 9 // 3+4+2 rows leave no room for a reply
	got = gpu.BatchRequest{}
	if _, err := engine.SubmitImage(t.Context(), req); !errors.Is(err, serve.ErrInvalidRequest) || got.Prompt != nil {
		t.Fatalf("full context: %v", err)
	}
	if len(engine.slot) != 0 {
		t.Fatal("a refused request keeps the projector")
	}
}

func TestSharesMediaDecoder(t *testing.T) {
	for _, c := range []struct {
		arch  string
		paged bool
		want  bool
	}{{"qwen35", true, true}, {"qwen35moe", true, true}, {"qwen3vl", true, true}, {"gemma3", true, false}, {"qwen35", false, false}} {
		if sharesMediaDecoder(c.arch, c.paged) != c.want {
			t.Errorf("%s, paged %v: want %v", c.arch, c.paged, c.want)
		}
	}
}

// Requests that join the batch reserve the projector and image cache only.
func TestPlanSharesMediaKV(t *testing.T) {
	const projector = 100 << 20
	vision := visionMemory{fixed: gib + projector, kv: 32 << 10, scratch: 128 << 10, projector: projector}
	vision, err := vision.withImageCache(8 << 20)
	if err != nil {
		t.Fatal(err)
	}
	plan := func(batches, contiguous bool) (Plan, string) {
		t.Helper()
		cfg := settings{parallel: 1, userSet: map[string]bool{}, microBatch: 512, batchSize: 512}
		if contiguous {
			cfg.userSet["kv-unified"] = true
		}
		cfg.planning.vision = vision
		cfg.planning.vision.batches = batches
		p, err := MakePlan(planningHost(16), plannerFixture(t), nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		return p, strings.Join(p.Reasons, "\n")
	}
	shared, reason := plan(true, false)
	if !strings.Contains(reason, "reserved 0.16 GiB for --mmproj, whose requests share the KV pool, including 64 MiB for projected images") ||
		strings.Contains(reason, "media decoder") || strings.Contains(reason, "recurrent image checkpoint") {
		t.Fatal(reason)
	}
	separate, reason := plan(false, false)
	if !strings.Contains(reason, "one media decoder with") {
		t.Fatal(reason)
	}
	if shared.PoolBytes < separate.PoolBytes {
		t.Fatalf("sharing shrank the pool from %d to %d bytes", separate.PoolBytes, shared.PoolBytes)
	}
	if _, reason = plan(true, true); !strings.Contains(reason, "one media decoder with") {
		t.Fatalf("without a shared pool the plan lost the media decoder:\n%s", reason)
	}
}
