//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// A smaller draft model of the same vocabulary leaves greedy output exactly
// as the target alone produces it, and the target is a copy of the draft at
// the same seed, so most drafts are accepted.
func TestBatchedMetalDraftModelKeepsGreedyOutput(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	open := func(layers int, seed uint64) *gguf.RawFileHandle {
		model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 128, Ctx: 128, Dim: 128, Heads: 2, KVHeads: 1, Layers: layers, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, seed)
		if err != nil {
			t.Fatal(err)
		}
		meta, tensors := nlp.LlamaToGGUF(model)
		return mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.F16 })
	}
	targetRaw := open(2, 5)
	generate := func(draftRaw *gguf.RawFileHandle, draftContext, max int, pMin float32) ([]int, nlp.SpecStats) {
		target, err := NewBatchedQuantMetalFromGGUF(targetRaw, 1, 128)
		if err != nil {
			t.Fatal(err)
		}
		cfg := BatchSchedulerConfig{Speculative: SpeculativeOff}
		if draftRaw != nil {
			draft, err := NewBatchedQuantMetalFromGGUF(draftRaw, 1, draftContext)
			if err != nil {
				t.Fatal(err)
			}
			cfg = BatchSchedulerConfig{Speculative: SpeculativeDraft, Draft: &DraftModel{Decoder: draft, Max: max, MinProbability: pMin, PrefillChunk: 3}}
		}
		sch, err := NewBatchScheduler(target, cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer sch.Close()
		ctx := context.Background()
		stream, err := sch.Submit(ctx, BatchRequest{Prompt: []int{3, 17, 42, 9, 77, 5, 64, 2}, MaxNew: 48})
		if err != nil {
			t.Fatal(err)
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				return out, stream.SpeculationStats()
			}
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, token)
		}
	}
	want, _ := generate(nil, 0, 0, 0)
	for _, tc := range []struct {
		name         string
		draft        *gguf.RawFileHandle
		context, max int
	}{
		{"same model", targetRaw, 128, 3},
		{"draft ends during generation", targetRaw, 16, 3},
		{"same model, long drafts", targetRaw, 128, 8},
		{"unrelated model", open(1, 99), 128, 4},
	} {
		got, stats := generate(tc.draft, tc.context, tc.max, 0)
		t.Logf("%s: %+v", tc.name, stats)
		if !slices.Equal(got, want) {
			t.Fatalf("%s: drafted output %v differs from %v", tc.name, got, want)
		}
		if tc.draft == targetRaw && (stats.Proposed == 0 || stats.Accepted < stats.Proposed*9/10) {
			t.Errorf("%s: the target rejected its own drafts: %+v", tc.name, stats)
		}
		if tc.draft != targetRaw && stats.Proposed == 0 {
			t.Errorf("%s: nothing was drafted", tc.name)
		}
	}

	got, stats := generate(targetRaw, 128, 3, 0.01)
	if !slices.Equal(got, want) || stats.Accepted == 0 {
		t.Fatalf("probability gate: output %v stats %+v", got, stats)
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "0")
	host, hostStats := generate(targetRaw, 128, 3, 0.01)
	if !slices.Equal(host, got) || hostStats.Proposed != stats.Proposed || hostStats.Accepted != stats.Accepted {
		t.Fatalf("host and resident draft selection disagree: %+v %+v", hostStats, stats)
	}
}

// A truncated sequence continues exactly like a fresh sequence holding the
// kept prefix.
func TestBatchedMetalTruncateSequence(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Run("contiguous", func(t *testing.T) { checkMetalTruncate(t) })
	if (metal.Backend{}).PagedF16KVAvailable() {
		t.Run("pagedQ8", func(t *testing.T) { checkMetalTruncate(t, WithMetalKVPoolTokens(128), WithMetalKVQ8()) })
	}
}

func checkMetalTruncate(t *testing.T, options ...MetalBatchOption) {
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 128, Heads: 2, KVHeads: 1, Layers: 2, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 8)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	dec, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.F16 }), 2, 64, options...)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	// Rejected guesses cross a page boundary. Reuse that page after rollback.
	prompt := make([]int32, 31)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	logits := func(seq gpudecode.BatchSequence, token int32) []float32 {
		out, err := dec.Logits([]gpudecode.BatchSequence{seq}, []int32{token})
		if err != nil {
			t.Fatal(err)
		}
		defer out.Free()
		host := make([]float32, out.Cols())
		if err := out.DownloadF32(host); err != nil {
			t.Fatal(err)
		}
		return host
	}
	rolled, fresh := dec.NewSequence(), dec.NewSequence()
	prefill := dec.(gpudecode.BatchedLlamaPrefiller)
	if _, err := prefill.Prefill([]gpudecode.BatchSequence{rolled, fresh}, [][]int32{prompt, prompt}); err != nil {
		t.Fatal(err)
	}
	for _, token := range []int32{100, 101, 102} { // rejected guesses
		logits(rolled, token)
	}
	td := dec.(draftDecoder)
	if !td.canTruncate() {
		t.Fatal("a dense Metal decoder cannot truncate")
	}
	if err := td.truncateSequence(rolled, len(prompt)); err != nil {
		t.Fatal(err)
	}
	if rolled.Len() != len(prompt) {
		t.Fatalf("length %d after truncation", rolled.Len())
	}
	for _, token := range []int32{5, 6} {
		got, want := logits(rolled, token), logits(fresh, token)
		if !slices.Equal(got, want) {
			t.Fatalf("token %d: truncated sequence differs from a fresh one", token)
		}
	}
	if td.truncateSequence(rolled, rolled.Len()+1) == nil || td.truncateSequence(rolled, -1) == nil {
		t.Fatal("truncated past the sequence")
	}
	rolled.Release()
	if td.truncateSequence(rolled, 0) == nil {
		t.Fatal("truncated a released draft sequence")
	}
}

// Exercise the draft slot separately so a target cache hit cannot mask a
// full draft prefill. Each call consumes the prompt and proposes one token.
func TestMetalDraftPrefixReuse(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 8)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	dec, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.F16 }), 1, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	run := func(prompt []int, reuse bool, consumed, wantRows int, finishErr error) int {
		t.Helper()
		r := &scheduledBatchRequest{
			history: prompt, pos: len(prompt) - 1, reusePrompt: reuse,
			stream: &BatchStream{tokens: make(chan BatchToken)}, stopWake: func() bool { return false },
		}
		var b batchIteration
		if n, err := b.draftTokens(r, &DraftModel{Decoder: dec}, 1, 128, 128); err != nil || n != 1 {
			t.Fatalf("drafted %d tokens, err %v", n, err)
		}
		r.pos = consumed
		r.finish(finishErr)
		if len(b.draftPrompt) != wantRows {
			t.Fatalf("prefilled %d rows for %v, want %d", len(b.draftPrompt), prompt, wantRows)
		}
		return b.draftWindow[1]
	}
	prompt := []int{3, 17, 42, 9, 77}
	want := run(prompt, true, 5, 4, nil)
	if got := run(prompt, true, 5, 0, nil); got != want {
		t.Fatalf("cached draft %d, want %d", got, want)
	}
	other := []int{3, 17, 42, 8, 77}
	got := run(other, true, 5, 1, nil)
	if fresh := run(other, false, 5, 4, nil); got != fresh {
		t.Fatalf("divergent draft %d, want %d", got, fresh)
	}
	run(other, true, 5, 4, context.Canceled)
	run(other, true, 3, 4, nil) // stopped with unverified KV past the target
	run(other, true, 5, 4, nil)

	// Matching all but the last input still requires a prediction.
	changed := []int{3, 17, 42, 8, 76}
	partial := &scheduledBatchRequest{history: changed, promptLen: len(changed), pos: len(changed) - 1, reusePrompt: true}
	var step batchIteration
	draft := &DraftModel{Decoder: dec}
	if n, err := step.draftTokens(partial, draft, 1, 128, 128); err != nil || n != 1 || len(step.draftPrompt) != 0 {
		t.Fatalf("changed last input drafted %d, err %v", n, err)
	}
	partial.draftSeq.Release()
	run(other, true, 5, 4, nil)

	// A full prefix hit defers drafting until the target emits a token.
	r := &scheduledBatchRequest{history: other, promptLen: len(other), pos: len(other) - 1, reusePrompt: true}
	if n, err := step.draftTokens(r, draft, 3, 128, 128); err != nil || n != 0 || r.draftLen != r.promptLen {
		t.Fatalf("cached first step drafted %d at %d, err %v", n, r.draftLen, err)
	}
	defer r.draftSeq.Release()
	r.history = append(r.history, got)
	r.pos++
	if n, err := step.draftTokens(r, draft, 3, 128, 128); err != nil || n != 3 || len(step.draftPrompt) != 0 {
		t.Fatalf("drafted %d after catching up %v, err %v", n, step.draftPrompt, err)
	}
}

func TestMetalDraftTargetPrefill(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := batchPrefixFixture(t, "llama", 128)
	open := func() gpudecode.BatchedLlama {
		t.Helper()
		d, err := NewBatchedQuantMetalFromGGUF(raw, 1, 128)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	prompt := []int{3, 17, 42, 9, 77}
	run := func(tile, batch, chunk, count int) ([]int, nlp.SpecStats) {
		t.Helper()
		target := open()
		target.(*batchedMetalDecoder).shortPrefillTile = tile
		sch, err := NewBatchScheduler(target, BatchSchedulerConfig{
			ReusePrompt: true, PrefillBatch: batch, Speculative: SpeculativeDraft,
			Draft: &DraftModel{Decoder: open(), PrefillChunk: chunk, Max: 3},
		})
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			sch.Close()
			if m := sch.Metrics(); m.PrefillTokens != uint64(len(prompt)-1) || m.Generated != uint64(count) {
				t.Errorf("unexpected accounting %+v", m)
			}
		}()
		ctx := context.Background()
		stream, err := sch.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: count})
		if err != nil {
			t.Fatal(err)
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, token)
		}
		return out, stream.SpeculationStats()
	}
	// With two outputs there is only room to propose on the first step.
	want, stats := run(5, 5, 5, 2)
	if len(want) != 2 || stats.Proposed != 0 {
		t.Fatalf("fused prefill got %v, stats %+v", want, stats)
	}
	for _, limits := range [][3]int{{0, 5, 5}, {4, 5, 5}, {5, 4, 5}, {5, 5, 4}} {
		got, stats := run(limits[0], limits[1], limits[2], 2)
		if !slices.Equal(got, want) || stats.Proposed != 1 {
			t.Fatalf("limits %v got %v, stats %+v", limits, got, stats)
		}
	}
	got, stats := run(5, 5, 5, 9)
	ref, _ := run(0, 5, 5, 9)
	if !slices.Equal(got, ref) || stats.Accepted == 0 {
		t.Fatalf("continuation %v, want %v, stats %+v", got, ref, stats)
	}
}
