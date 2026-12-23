//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// loraFixtureAdapter draws an adapter over the given targets of every layer.
func loraFixtureAdapter(t *testing.T, base map[string]*tensor.Tensor, layers, rank int, alpha float64, seed uint64, targets ...string) *nlp.LoRAAdapter {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 99))
	a := &nlp.LoRAAdapter{Arch: "llama", Alpha: alpha, Pairs: map[string]nlp.LoRAPair{}}
	draw := func(shape tensor.Shape, std float64) *tensor.Tensor {
		x := tensor.New(tensor.F32, shape)
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(rng.NormFloat64() * std)
		}
		return x
	}
	for l := range layers {
		for _, target := range targets {
			name := fmt.Sprintf("blk.%d.%s.weight", l, target)
			w := base[name]
			if w == nil {
				t.Fatalf("fixture lacks %s", name)
			}
			out, in := w.Shape()[0], w.Shape()[1]
			a.Pairs[name] = nlp.LoRAPair{A: draw(tensor.Shape{rank, in}, 1/math.Sqrt(float64(in))), B: draw(tensor.Shape{out, rank}, 0.2)}
		}
	}
	return a
}

// loraMix is one row of the mixed batch: a scale per adapter.
type loraMix []float32

func TestLoRASequenceConcurrentScales(t *testing.T) {
	decoder := &batchedMetalDecoder{lora: &metalLoRA{defaults: []float32{0}}}
	sequence := &metalBatchSequence{decoder: decoder}
	done := make(chan error, 1)
	go func() {
		for i := range 1000 {
			if err := sequence.SetLoRAScales([]float32{float32(i % 2)}); err != nil {
				done <- err
				return
			}
		}
		done <- nil
	}()
	for range 1000 {
		scales := sequence.LoRAScales()
		if len(scales) != 1 || (scales[0] != 0 && scales[0] != 1) {
			t.Errorf("read unexpected scales %v", scales)
		}
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

// TestBatchedMetalLoRAMatchesMergedWeights serves the base model and three
// adapters, plus a row mixing two adapters, in one batch. Every row's logits
// must match a decoder whose weights have that row's adapters merged in.
func TestBatchedMetalLoRAMatchesMergedWeights(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	for _, arch := range []string{"llama", "qwen2", "qwen3"} {
		for _, prefill := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/prefill=%v", arch, prefill), func(t *testing.T) { testLoRAParity(t, arch, prefill) })
		}
	}
}

func testLoRAParity(t *testing.T, arch string, prefill bool) {
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	headDim := cfg.Dim / cfg.Heads
	rng := rand.New(rand.NewPCG(5, 5))
	vector := func(n int) *tensor.Tensor {
		x := tensor.New(tensor.F64, tensor.Shape{n})
		for i := range x.Storage().F64() {
			x.Storage().F64()[i] = rng.NormFloat64() * 0.1
		}
		return x
	}
	var meta map[string]any
	var tensors map[string]*tensor.Tensor
	switch arch {
	case "llama":
		meta, tensors = nlp.LlamaToGGUF(model)
	case "qwen2":
		for _, b := range model.Blocks {
			b.Bq, b.Bk, b.Bv = vector(cfg.Dim), vector(cfg.KVHeads*headDim), vector(cfg.KVHeads*headDim)
		}
		meta, tensors = nlp.Qwen2ToGGUF(model)
	case "qwen3":
		for _, b := range model.Blocks {
			b.QNorm, b.KNorm = nn.NewRMSNorm(tensor.F64, headDim), nn.NewRMSNorm(tensor.F64, headDim)
		}
		meta, tensors = nlp.Qwen3ToGGUF(model)
	}
	f16 := func(string) gguf.QuantType { return gguf.F16 }
	all := []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"}
	adapters := []*nlp.LoRAAdapter{
		loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, "attn_q", "attn_v"),
		loraFixtureAdapter(t, tensors, cfg.Layers, 4, 0, 2, all...),
		loraFixtureAdapter(t, tensors, cfg.Layers, 16, 8, 3, "attn_output", "ffn_down", "ffn_gate"),
	}
	mixes := []loraMix{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.5, -1.5, 0}}

	var options []MetalBatchOption
	for _, a := range adapters {
		options = append(options, WithMetalLoRA(a, 0))
	}
	raw := mappedQuantFixture(t, meta, tensors, f16)
	batch, err := NewBatchedQuantMetalFromGGUF(raw, len(mixes), 64, options...)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()

	prompts := [][]int32{{3, 17, 42, 9, 77, 5}, {8, 1, 64, 33, 2, 90}, {11, 12, 13, 14, 15, 16}, {100, 4, 4, 4, 27, 61}, {7, 70, 7, 70, 7, 70}}
	seqs := make([]gpudecode.BatchSequence, len(mixes))
	for i, mix := range mixes {
		seqs[i] = batch.NewSequence()
		if err := seqs[i].(LoRASequence).SetLoRAScales(mix); err != nil {
			t.Fatal(err)
		}
	}
	run := stepLogits
	if prefill {
		run = prefillLogits
	}
	got := run(t, batch, seqs, prompts)

	for i, mix := range mixes {
		merged := make(map[string]*tensor.Tensor, len(tensors))
		for name, w := range tensors {
			merged[name] = w
		}
		for a, scale := range mix {
			if scale != 0 {
				if err := adapters[a].Merge(merged, float64(scale)); err != nil {
					t.Fatal(err)
				}
			}
		}
		ref, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, merged, f16), 1, 64)
		if err != nil {
			t.Fatal(err)
		}
		want := run(t, ref, []gpudecode.BatchSequence{ref.NewSequence()}, prompts[i:i+1])
		ref.Close()
		baseDiff, diff, scale := 0.0, 0.0, 0.0
		for s := range want {
			for j, w := range want[s][0] {
				diff = max(diff, math.Abs(float64(got[s][i][j]-w)))
				baseDiff = max(baseDiff, math.Abs(float64(got[s][0][j]-w)))
				scale = max(scale, math.Abs(float64(w)))
			}
		}
		t.Logf("mix %v: max |Δlogit| %.2e vs merged (logit scale %.2f), %.2e vs base row", mix, diff, scale, baseDiff)
		if diff > 5e-3*scale {
			t.Errorf("mix %v: logits differ from merged weights by %.3e", mix, diff)
		}
		if i > 0 && baseDiff < 50*diff {
			t.Errorf("mix %v: adapter barely changes logits (%.3e vs %.3e)", mix, baseDiff, diff)
		}
	}
}

// A mask left over from an earlier batch must never contribute when
// the next batch selects only adapters for other projections.
func TestBatchedMetalLoRASwitchTargets(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	raw := mappedQuantFixture(t, meta, tensors, nil)
	query := loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, "attn_q")
	down := loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 2, "ffn_down")
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 32, WithMetalLoRA(query, 0), WithMetalLoRA(down, 0))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	layer := dec.(*batchedMetalDecoder).lora.layers[0]
	run := func(scales []float32) []float32 {
		t.Helper()
		seq := dec.NewSequence()
		defer seq.Release()
		if err := seq.(LoRASequence).SetLoRAScales(scales); err != nil {
			t.Fatal(err)
		}
		out := stepLogits(t, dec, []gpudecode.BatchSequence{seq}, [][]int32{{3, 5}})
		if b := dec.(*batchedMetalDecoder); b.nextDecode == nil || !slices.Equal(b.nextStates, []uint32{0, uint32(seq.Len())}) {
			t.Fatal("missing staged decode for the current LoRA sequence")
		}
		if layer.qkv.active() != (scales[0] != 0) || layer.down.active() != (scales[1] != 0) {
			t.Fatalf("wrong active projections for scales %v", scales)
		}
		return out[1][0]
	}
	first := run([]float32{1, 0})
	if layer.down.mask.buf.b != nil {
		t.Fatal("uploaded a mask for an unused projection")
	}
	base := run([]float32{0, 0})
	second := run([]float32{0, -0.5})
	if slices.Equal(base, first) || slices.Equal(base, second) {
		t.Fatal("inactive adapter mix reused a steered result")
	}
	if slices.Equal(first, second) {
		t.Fatal("switching targets had no effect")
	}
	if !slices.Equal(first, run([]float32{1, 0})) {
		t.Fatal("stale down projection changed query-only logits")
	}
}

// prefillLogits prefills all but the last prompt token of every sequence in
// one call and returns the logits of the last token.
func prefillLogits(t *testing.T, dec gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, prompts [][]int32) [][][]float32 {
	t.Helper()
	heads := make([][]int32, len(prompts))
	last := make([][]int32, len(prompts))
	for i, p := range prompts {
		heads[i], last[i] = p[:len(p)-1], p[len(p)-1:]
	}
	if _, err := dec.(gpudecode.BatchedLlamaPrefiller).Prefill(seqs, heads); err != nil {
		t.Fatal(err)
	}
	return stepLogits(t, dec, seqs, last)
}

// stepLogits feeds the prompts one token per step and returns, per step, the
// logits of every row.
func stepLogits(t *testing.T, dec gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, prompts [][]int32) [][][]float32 {
	t.Helper()
	var out [][][]float32
	for step := range prompts[0] {
		tokens := make([]int32, len(seqs))
		for i := range seqs {
			tokens[i] = prompts[i][step]
		}
		logits, err := dec.Logits(seqs, tokens)
		if err != nil {
			t.Fatal(err)
		}
		host := make([]float32, logits.Rows()*logits.Cols())
		if err := logits.DownloadF32(host); err != nil {
			t.Fatal(err)
		}
		logits.Free()
		rows := make([][]float32, len(seqs))
		for i := range rows {
			rows[i] = host[i*logits.Cols() : (i+1)*logits.Cols()]
		}
		out = append(out, rows)
	}
	return out
}

// TestBatchedMetalLoRAPrefixReuse checks that cached prompt KV is reused only
// by sequences with the same adapter scales, in contiguous and paged KV.
func TestBatchedMetalLoRAPrefixReuse(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 160, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	adapters := []*nlp.LoRAAdapter{
		loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, "attn_k", "attn_v"),
		loraFixtureAdapter(t, tensors, cfg.Layers, 4, 0, 2, "attn_v"),
	}
	prompt := make([]int, 70)
	for i := range prompt {
		prompt[i] = (i*37 + 5) % cfg.Vocab
	}
	prefix := make([]int32, len(prompt)-1)
	for i := range prefix {
		prefix[i] = int32(prompt[i])
	}
	for _, paged := range []bool{false, true} {
		t.Run(fmt.Sprintf("paged=%v", paged), func(t *testing.T) {
			options := []MetalBatchOption{WithMetalLoRA(adapters[0], 0), WithMetalLoRA(adapters[1], 0)}
			if paged {
				options = append(options, WithMetalKVPoolBytes(32<<20))
			}
			dec, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, tensors, nil), 2, 128, options...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			run := func(scales []float32) (cached int, logits []float32) {
				t.Helper()
				seq := b.NewLoRASequenceForPrompt(prompt, scales).(*metalBatchSequence)
				cached = seq.Len()
				if cached < len(prefix) {
					if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{prefix[cached:]}); err != nil {
						t.Fatal(err)
					}
				}
				seq.RememberPrompt(prompt[:len(prompt)-1])
				out := stepLogits(t, b, []gpudecode.BatchSequence{seq}, [][]int32{{int32(prompt[len(prompt)-1])}})
				seq.RememberConsumed(prompt)
				seq.Release()
				return cached, out[0][0]
			}
			first, a := run([]float32{1, 0})
			if first != 0 {
				t.Fatalf("fresh decoder reused %d tokens", first)
			}
			if paged {
				// Pin the matching slot. Both indexed pages and a live
				// partial tail must be isolated by the effective adapter mix.
				owner := b.NewLoRASequenceForPrompt(prompt, []float32{1, 0})
				for _, length := range []int{metalKVPageTokens, len(prompt)} {
					for _, scale := range []float32{0.5, 1} {
						peer := b.NewLoRASequenceForPrompt(prompt[:length], []float32{scale, 0})
						want := 0
						if scale == 1 {
							want = length - 1
						}
						if peer.Len() != want {
							t.Fatalf("length %d scale %g reused %d rows, want %d", length, scale, peer.Len(), want)
						}
						peer.Release()
					}
				}
				owner.(*metalBatchSequence).RememberConsumed(prompt[:owner.Len()])
				owner.Release()
			}
			for _, c := range []struct {
				scales []float32
				reuse  bool
			}{{[]float32{0, 0}, false}, {[]float32{0, 1}, false}, {[]float32{1, 0}, true}, {[]float32{0.5, 0}, false}} {
				// A fresh run of the first mix restores its cache for the next case.
				cached, got := run(c.scales)
				if (cached > 0) != c.reuse {
					t.Errorf("scales %v reused %d prompt tokens, want reuse %v", c.scales, cached, c.reuse)
				}
				if c.reuse {
					for i := range a {
						if math.Abs(float64(got[i]-a[i])) > 1e-5 {
							t.Fatalf("reused logits differ at %d: %g vs %g", i, got[i], a[i])
						}
					}
				}
				run([]float32{1, 0})
			}
		})
	}
}

// TestBatchedMetalLoRAGroupedQKV checks the adapter deltas on Qwen's grouped
// [q | k | v] projection against the separate q, k and v projections of the
// same quantized weights.
func TestBatchedMetalLoRAGroupedQKV(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Run("all", func(t *testing.T) { checkLoRAGroupedQKV(t, "attn_q", "attn_k", "attn_v") })
	// A grouped key-only update must leave space for the absent Q and V
	// bands. The separate path reads K at the same nonzero offset.
	t.Run("key-only", func(t *testing.T) { checkLoRAGroupedQKV(t, "attn_k") })
}

func checkLoRAGroupedQKV(t *testing.T, targets ...string) {
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	headDim := cfg.Dim / cfg.Heads
	for _, b := range model.Blocks {
		b.QNorm, b.KNorm = nn.NewRMSNorm(tensor.F64, headDim), nn.NewRMSNorm(tensor.F64, headDim)
	}
	meta, tensors := nlp.Qwen3ToGGUF(model)
	adapters := []*nlp.LoRAAdapter{
		loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, targets...),
		loraFixtureAdapter(t, tensors, cfg.Layers, 4, 0, 2, "attn_k", "ffn_up"),
	}
	mixes := []loraMix{{0, 0}, {1, 0}, {0, 1}, {0.5, 2}}
	prompts := [][]int32{{3, 17, 42, 9}, {8, 1, 64, 33}, {11, 12, 13, 14}, {100, 4, 4, 27}}
	run := func(separate bool) [][][]float32 {
		raw := mappedQuantFixture(t, meta, tensors, nil)
		dec, err := NewBatchedQuantMetalFromGGUF(raw, len(mixes), 64, WithMetalLoRA(adapters[0], 0), WithMetalLoRA(adapters[1], 0))
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		b := dec.(*batchedMetalDecoder)
		grouped := 0
		for i := range b.model.blocks {
			if b.model.blocks[i].wqkvPrefill != nil && b.model.blocks[i].minMixedQKVRows <= len(mixes) {
				grouped++
			}
			if separate {
				b.model.blocks[i].wqkvPrefill = nil
			}
		}
		if !separate && grouped == 0 {
			// The grouped projection needs short-prefill support from the
			// device's kernels; CI's virtual GPUs lack it.
			t.Skip("this device does not group q/k/v projections at this batch size")
		}
		seqs := make([]gpudecode.BatchSequence, len(mixes))
		for i, mix := range mixes {
			seqs[i] = dec.NewSequence()
			if err := seqs[i].(LoRASequence).SetLoRAScales(mix); err != nil {
				t.Fatal(err)
			}
		}
		return stepLogits(t, dec, seqs, prompts)
	}
	got, want := run(false), run(true)
	worst, scale := 0.0, 0.0
	for s := range want {
		for i := range want[s] {
			for j, w := range want[s][i] {
				worst = max(worst, math.Abs(float64(got[s][i][j]-w)))
				scale = max(scale, math.Abs(float64(w)))
			}
		}
	}
	t.Logf("grouped vs separate q/k/v: max |Δlogit| %.2e (logit scale %.2f)", worst, scale)
	if worst > 2e-3*scale {
		t.Fatalf("grouped q/k/v adapters differ from separate projections by %.3e", worst)
	}
}

// TestBatchedMetalLoRARequests runs per-request adapter scales through
// GenerateBatch and the BatchScheduler. Each request's greedy tokens must
// match a decoder with that request's adapter merged into its weights, and
// a cached prompt must not carry one request's adapter into another.
func TestBatchedMetalLoRARequests(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 11)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	f16 := func(string) gguf.QuantType { return gguf.F16 }
	adapter := loraFixtureAdapter(t, tensors, cfg.Layers, 8, 0, 4, "attn_q", "attn_v", "ffn_down")
	prompt := []int{3, 17, 42, 9, 77, 5, 8, 1}
	const maxNew = 12

	greedy := func(scale float32) []int {
		merged := maps.Clone(tensors)
		if scale != 0 {
			if err := adapter.Merge(merged, float64(scale)); err != nil {
				t.Fatal(err)
			}
		}
		dec, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, merged, f16), 1, 64)
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		out, err := GenerateBatch(dec, []BatchRequest{{Prompt: prompt, MaxNew: maxNew}})
		if err != nil {
			t.Fatal(err)
		}
		return out[0][len(prompt):]
	}
	want := map[float32][]int{0: greedy(0), 1: greedy(1), -2: greedy(-2)}
	if slices.Equal(want[0], want[1]) || slices.Equal(want[0], want[-2]) {
		t.Fatalf("adapter does not change greedy tokens: base %v, +1 %v, -2 %v", want[0], want[1], want[-2])
	}
	scales := []float32{1, 0, -2, 1}

	lora := func() gpudecode.BatchedLlama {
		dec, err := NewBatchedQuantMetalFromGGUF(mappedQuantFixture(t, meta, tensors, f16), len(scales), 64, WithMetalLoRA(adapter, 0))
		if err != nil {
			t.Fatal(err)
		}
		return dec
	}
	t.Run("GenerateBatch", func(t *testing.T) {
		dec := lora()
		defer dec.Close()
		requests := make([]BatchRequest, len(scales))
		for i, s := range scales {
			requests[i] = BatchRequest{Prompt: prompt, MaxNew: maxNew, LoRA: []float32{s}}
		}
		out, err := GenerateBatch(dec, requests)
		if err != nil {
			t.Fatal(err)
		}
		for i, s := range scales {
			if got := out[i][len(prompt):]; !slices.Equal(got, want[s]) {
				t.Errorf("request %d (scale %v) generated %v, want %v", i, s, got, want[s])
			}
		}
	})
	t.Run("BatchScheduler", func(t *testing.T) {
		s, err := NewBatchScheduler(lora(), BatchSchedulerConfig{ReusePrompt: true})
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		// One after another, so every later request finds the shared prompt
		// cached by an earlier one.
		for i, scale := range append(scales, 0, -2) {
			stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: maxNew, LoRA: []float32{scale}})
			if err != nil {
				t.Fatal(err)
			}
			var got []int
			for {
				token, err := stream.Next(ctx)
				if err == io.EOF {
					break
				}
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, token)
			}
			if !slices.Equal(got, want[scale]) {
				t.Errorf("request %d (scale %v) generated %v, want %v", i, scale, got, want[scale])
			}
		}
		if _, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, LoRA: []float32{1, 1}}); err == nil {
			t.Error("two scales for one adapter were accepted")
		}
	})
}

func TestMetalPagedLoRAOverlap(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	raw := mappedQuantFixture(t, meta, tensors, nil)
	adapter := loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, "attn_q", "ffn_down")
	run := func(async bool) []float32 {
		dec, err := NewBatchedMetalFromGGUF(raw, 2, 96, WithMetalKVPoolTokens(192), WithMetalLoRA(adapter, 0))
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		b := dec.(*batchedMetalDecoder)
		b.model.ops.asyncEncode = async
		open := func(scale float32) gpudecode.BatchSequence {
			seq := dec.NewSequence()
			if err := seq.(LoRASequence).SetLoRAScales([]float32{scale}); err != nil {
				t.Fatal(err)
			}
			return seq
		}
		a, c := open(1), open(-.5)
		var values []float32
		step := func(seqs ...gpudecode.BatchSequence) {
			tokens := []int32{7, 11}
			logits, err := dec.Logits(seqs, tokens[:len(seqs)])
			if err != nil {
				t.Fatal(err)
			}
			row := make([]float32, logits.Rows()*logits.Cols())
			if err := logits.DownloadF32(row); err != nil {
				t.Fatal(err)
			}
			logits.Free()
			values = append(values, row...)
			if async && b.nextDecode == nil {
				t.Fatal("missing staged decode")
			}
		}
		step(a, c)
		step(a, c)
		step(c, a)
		step(a)
		step(c, a)
		c.Release()
		if b.nextDecode != nil {
			t.Fatal("release retained a staged batch")
		}
		c = open(0)
		step(c, a)
		step(c, a)
		a.Release()
		c.Release()
		return values
	}
	if !slices.Equal(run(false), run(true)) {
		t.Fatal("reordering or replacing LoRA sequences changed logits")
	}
}

// A shared token prefix is reusable only within the same adapter mix.
// Queue all mixes before starting the scheduler to force one admission wave.
func TestMetalConcurrentLoRAPrefix(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	raw := mappedQuantFixture(t, meta, tensors, nil)
	a := loraFixtureAdapter(t, tensors, cfg.Layers, 8, 16, 1, "attn_k", "attn_v")
	b := loraFixtureAdapter(t, tensors, cfg.Layers, 4, 0, 2, "attn_v")
	scales := [][]float32{nil, {0, 1}, {1, 0}, {0, 0}, {0, 1}, {.5, 0}}
	prompt := make([]int, 70)
	for i := range prompt {
		prompt[i] = (i*37 + 5) % cfg.Vocab
	}
	for _, paged := range []bool{false, true} {
		t.Run(fmt.Sprintf("paged=%v", paged), func(t *testing.T) {
			options := []MetalBatchOption{WithMetalLoRA(a, 1), WithMetalLoRA(b, 0)}
			if paged {
				options = append(options, WithMetalKVPoolBytes(32<<20))
			}
			open := func(n int) *batchedMetalDecoder {
				dec, err := NewBatchedQuantMetalFromGGUF(raw, n, 128, options...)
				if err != nil {
					t.Fatal(err)
				}
				return dec.(*batchedMetalDecoder)
			}
			ref := open(1)
			defer ref.Close()
			dec := open(len(scales))
			scheduler, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
			if err != nil {
				t.Fatal(err)
			}

			ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
			defer cancel()
			streams := make([]*BatchStream, len(scales))
			samplers := make([]prefixProbeSampler, len(scales))
			for i, mix := range scales {
				streams[i], err = scheduler.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, LoRA: mix, Sampler: &samplers[i]})
				if err != nil {
					t.Fatal(err)
				}
			}
			go scheduler.run()
			defer scheduler.Close()
			ids := make([]int32, len(prompt))
			for j, v := range prompt {
				ids[j] = int32(v)
			}
			for i, stream := range streams {
				if _, err := stream.Next(ctx); err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(ctx); err != io.EOF {
					t.Fatalf("stream %d ended with %v", i, err)
				}
				want := 0
				if i == 2 || i == 4 {
					want = 64
					if paged {
						want = len(prompt) - 1
					}
				}
				if got := stream.CachedPromptTokens(); got != want {
					t.Errorf("row %d reused %d tokens, want %d", i, got, want)
				}
				seq := ref.NewSequence().(*metalBatchSequence)
				if err := seq.SetLoRAScales(scales[i]); err != nil {
					t.Fatal(err)
				}
				if _, err := ref.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{ids[:len(ids)-1]}); err != nil {
					t.Fatal(err)
				}
				logits := stepLogits(t, ref, []gpudecode.BatchSequence{seq}, [][]int32{ids[len(ids)-1:]})
				seq.Release()
				expected := logits[0][0]
				if len(samplers[i].logits) != len(expected) {
					t.Fatal("missing sampled logits")
				}
				for j, v := range samplers[i].logits {
					if !(math.Abs(v-float64(expected[j])) <= .008*max(1, math.Abs(float64(expected[j])))) {
						t.Errorf("row %d logit %d: got %g, independent %g", i, j, v, expected[j])
						break
					}
				}
			}
			// A forked slot must keep its mix when published for later requests.
			dec.mu.Lock()
			defer dec.mu.Unlock()
			for i, mix := range scales {
				if dec.prefixes[i].lora != dec.loraKeyFor(mix) {
					t.Errorf("idle slot %d lost adapter mix %v", i, mix)
				}
			}
		})
	}
}
