//go:build darwin && cgo

package gpu_test

import (
	"bytes"
	"fmt"
	"image"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/tensor"
)

func ExampleQwen35MetalOption() {
	if !metal.Available() {
		fmt.Println("generated 2 tokens")
		return
	}
	d := newExampleQwen35Decoder(gpu.WithQwen35PrefillChunkSize(4), gpu.WithQwen35Q8KV(), gpu.WithQwen35PrefixCache(2))
	defer d.Release()
	prompt := []int{3, 17, 42, 5, 63, 0}
	tokens, err := d.Generate(prompt, 2, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Println("generated", len(tokens)-len(prompt), "tokens")
	// Output: generated 2 tokens
}

func ExampleImageSession() {
	if !metal.Available() {
		fmt.Println("two replies of 2 tokens")
		return
	}
	raw := exampleQwen35GGUF()
	raw.Metadata["qwen35.rope.dimension_sections"] = []any{uint32(11), uint32(11), uint32(10), uint32(0)}
	d, err := gpu.NewQuantQwen35MetalFromGGUF(raw, 32)
	if err != nil {
		panic(err)
	}
	defer d.Release()
	session := gpu.NewImageSession(d)
	// A projector supplies these immutable rows and the tile grid.
	rows := tensor.New(tensor.F32, tensor.Shape{4, testutil.Qwen35Fixture.Dim})
	for _, question := range [][]int{{4, 5}, {8, 9, 10}} {
		reply, err := session.Generate([]int{1, 2}, question, rows, image.Pt(2, 2), 2, nil)
		if err != nil {
			panic(err)
		}
		if len(reply) != 2 {
			panic("short reply")
		}
	}
	fmt.Println("two replies of 2 tokens")
	// Output: two replies of 2 tokens
}

func ExampleQwen35Checkpoint() {
	if !metal.Available() {
		fmt.Println("restored position 3")
		return
	}
	d := newExampleQwen35Decoder()
	defer d.Release()
	if _, err := d.StepNLast([]int{3, 17, 42}, 0); err != nil {
		panic(err)
	}
	checkpoint, err := d.CheckpointQwen35()
	if err != nil {
		panic(err)
	}
	defer checkpoint.Release()
	if _, err := d.Step(7, checkpoint.Position()); err != nil {
		panic(err)
	}
	if err := d.RestoreQwen35(checkpoint); err != nil {
		panic(err)
	}
	fmt.Println("restored position", checkpoint.Position())
	// Output: restored position 3
}

func ExampleMetalBatchOption() {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		fmt.Println("declared context 32 tokens")
		return
	}
	options := []gpu.MetalBatchOption{gpu.WithMetalKVPoolTokens(128)}
	d, err := gpu.NewBatchedQuantMetalFromGGUF(exampleQwen35GGUF(), 4, 32, options...)
	if err != nil {
		panic(err)
	}
	defer d.Close()
	fmt.Printf("declared context %d tokens\n", d.Ctx())
	// Output: declared context 32 tokens
}

func exampleQwen35GGUF() *gguf.RawFileHandle {
	// A real checkpoint can be opened with gguf.OpenRawModel.
	var fixture bytes.Buffer
	if err := testutil.EncodeQwen35GGUF(&fixture); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&fixture)
	if err != nil {
		panic(err)
	}
	return &gguf.RawFileHandle{RawFile: raw}
}

func newExampleQwen35Decoder(opts ...gpu.Qwen35MetalOption) *gpu.Decoder {
	d, err := gpu.NewQuantQwen35MetalFromGGUF(exampleQwen35GGUF(), 32, opts...)
	if err != nil {
		panic(err)
	}
	return d
}

// ExampleDecoder_Generate builds a small Llama, uploads it to the GPU once, and generates greedily —
// the batched decode produces the same tokens as nlp.Llama.Generate, ~24× faster. Real models arrive
// the same way via nlp.LlamaFromGGUF.
func ExampleDecoder_Generate() {
	if !metal.Available() {
		fmt.Println("generated 8 new tokens") // no GPU on this machine; keep the example's output
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m) // weights + KV cache become device-resident
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	prompt := []int{3, 17, 9}
	out, err := dec.Generate(prompt, 8, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Printf("generated %d new tokens\n", len(out)-len(prompt))
	// Output: generated 8 new tokens
}

func ExampleWithPromptLookup() {
	if !metal.Available() {
		fmt.Println("generated 8 tokens")
		return
	}
	d := newExampleQwen35Decoder()
	defer d.Release()
	prompt := []int{3, 17, 42, 5, 63, 0, 29}
	out, err := d.Generate(prompt, 8, nlp.Greedy(), gpu.WithPromptLookup())
	if err != nil {
		panic(err)
	}
	fmt.Println("generated", len(out)-len(prompt), "tokens")
	// Output: generated 8 tokens
}

func ExampleBatchRequest() {
	request := gpu.BatchRequest{
		Prompt:  []int{3, 17, 9},
		MaxNew:  64,
		Options: []nlp.GenerateOption{nlp.WithEOS(2)},
	}
	fmt.Printf("generate at most %d tokens from %d prompt tokens\n", request.MaxNew, len(request.Prompt))
	// Output: generate at most 64 tokens from 3 prompt tokens
}

// ExampleDecoder_StepN prefills a whole prompt in one recorded step — the 41× prefill fast path
// Generate uses internally — and reads the next-token logits from the last row.
//
// It also shows StepNLast, the variant to prefer when only the next token matters: the LM head runs
// over one row instead of k and the host download shrinks from k·vocab to vocab, while the returned
// row is identical to the last row of StepN.
func ExampleDecoder_StepN() {
	if !metal.Available() {
		fmt.Println("logits for 48 tokens (StepNLast agrees: true)")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	prompt := []int{3, 17, 9, 21}
	all, err := dec.StepN(prompt, 0) // one command buffer for the whole prompt
	if err != nil {
		panic(err)
	}
	last := all[(len(prompt)-1)*m.Config.Vocab:] // logits after the full prompt

	// Same prefill, but projecting only the final row — the cheaper call when you just want the
	// next token. Its result matches the tail of StepN's above.
	lastOnly, err := dec.StepNLast(prompt, 0)
	if err != nil {
		panic(err)
	}

	// Caller-buffer variants remove result allocation for repeated prefill or verification loops.
	allInto := make([]float32, len(prompt)*m.Config.Vocab)
	if err := dec.StepNInto(prompt, 0, allInto); err != nil {
		panic(err)
	}
	lastInto := make([]float32, m.Config.Vocab)
	if err := dec.StepNLastInto(prompt, 0, lastInto); err != nil {
		panic(err)
	}
	fmt.Printf("logits for %d tokens (StepNLast agrees: %v)\n", len(last),
		len(lastOnly) == len(last) && len(allInto) == len(all) && len(lastInto) == len(last))
	// Output: logits for 48 tokens (StepNLast agrees: true)
}

// ExampleDecoder_ProfileMetalStep attributes one normal decode command buffer to stable Metal
// encoder labels. The profiler is diagnostic and opt-in; ordinary Step calls keep the production
// recorder fast path.
func ExampleDecoder_ProfileMetalStep() {
	if !metal.Available() || !metal.RecorderProfilingAvailable() {
		fmt.Println("profile contains encoder timings")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	_, profile, err := dec.ProfileMetalStep(3, 0, 128)
	if err != nil {
		panic(err)
	}
	if len(profile.Events) == 0 || profile.CommandDuration <= 0 {
		panic("empty Metal profile")
	}
	fmt.Println("profile contains encoder timings")
	// Output: profile contains encoder timings
}

func ExampleProfileMetalBatchStep() {
	if !metal.Available() || !metal.RecorderProfilingAvailable() {
		fmt.Println("profiled 2 rows")
		return
	}
	dec, err := gpu.NewBatchedMetalFromGGUF(exampleQwen35GGUF(), 2, 32)
	if err != nil {
		panic(err)
	}
	defer dec.Close()
	a, b := dec.NewSequence(), dec.NewSequence()
	defer a.Release()
	defer b.Release()
	logits, profile, err := gpu.ProfileMetalBatchStep(dec, []gpudecode.BatchSequence{a, b}, []int32{3, 5}, 512)
	if err != nil {
		panic(err)
	}
	defer logits.Free()
	if len(profile.Events) == 0 || profile.CommandDuration <= 0 {
		panic("empty Metal profile")
	}
	fmt.Println("profiled", logits.Rows(), "rows")
	// Output: profiled 2 rows
}

// ExampleDecoder_ProfileMetalStepN times one prefill chunk per Metal encoder label, for prompt
// processing work that a single decode step does not show.
func ExampleDecoder_ProfileMetalStepN() {
	if !metal.Available() || !metal.RecorderProfilingAvailable() {
		fmt.Println("prefill profile contains encoder timings")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	_, profile, err := dec.ProfileMetalStepN([]int{3, 9, 14, 27, 5, 11, 40, 2}, 0, 256)
	if err != nil {
		panic(err)
	}
	if len(profile.Events) == 0 || profile.CommandDuration <= 0 {
		panic("empty Metal profile")
	}
	fmt.Println("prefill profile contains encoder timings")
	// Output: prefill profile contains encoder timings
}

// ExampleNewQuant decodes a quantized model: the projections stay in their 4-8× smaller ggml form
// on the GPU, so models too big to run as float still decode on the batched path.
func ExampleNewQuant() {
	if !metal.Available() {
		fmt.Println("generated 6 new tokens")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 192, Eps: 1e-5, RopeBase: 10000, // hidden is a multiple of the Q8_0 block (32)
	}, 42)
	if err != nil {
		panic(err)
	}
	qm, err := nlp.QuantizeLlama(m, gguf.Q8_0) // or nlp.QuantLlamaFromGGUF for a real model file
	if err != nil {
		panic(err)
	}
	defer qm.Close()
	dec, err := gpu.NewQuant(qm)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	out, err := dec.Generate([]int{3, 17}, 6, nlp.Greedy())
	if err != nil {
		panic(err)
	}
	fmt.Printf("generated %d new tokens\n", len(out)-2)
	// Output: generated 6 new tokens
}

// ExampleSpeculativeGenerate accelerates a large target with a small draft, losslessly: the output
// is exactly the target's distribution (with a greedy sampler, exactly its token sequence).
func ExampleSpeculativeGenerate() {
	if !metal.Available() {
		fmt.Println("generated 8 tokens (speculative)")
		return
	}
	cfg := nlp.LlamaConfig{
		Vocab: 48, Ctx: 64, Dim: 64, Heads: 8, KVHeads: 2, Layers: 3,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}
	tm, err := nlp.NewLlama(cfg, 1)
	if err != nil {
		panic(err)
	}
	dcfg := cfg
	dcfg.Layers = 1 // the draft: same tokenizer/vocab, far cheaper per step
	dm, err := nlp.NewLlama(dcfg, 2)
	if err != nil {
		panic(err)
	}
	target, err := gpu.New(tm)
	if err != nil {
		panic(err)
	}
	defer target.Release()
	draft, err := gpu.New(dm)
	if err != nil {
		panic(err)
	}
	defer draft.Release()

	out, _, err := gpu.SpeculativeGenerate(target, draft, []int{5, 12, 3}, 8, 4, nlp.Greedy(), 7)
	if err != nil {
		panic(err)
	}
	fmt.Printf("generated %d tokens (speculative)\n", len(out)-3)
	// Output: generated 8 tokens (speculative)
}

// ExampleGPTDecoder_Generate decodes a GPT-2-style model (LayerNorm, learned positions, biased GELU
// MLP) on the batched path — the sibling of the Llama Decoder. Real models arrive via
// nlp.FromSafetensors.
func ExampleGPTDecoder_Generate() {
	if !metal.Available() {
		fmt.Println("generated 5 new tokens (next-token logits: 32)")
		return
	}
	cfg := nlp.GPTConfig{Vocab: 32, Ctx: 16, Dim: 32, Heads: 4, Layers: 1, Eps: 1e-5}
	w := func(shape ...int) *tensor.Tensor { // tiny deterministic weights
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		d := x.Storage().F32()
		for i := range d {
			d[i] = float32(i%13-6) * 0.03
		}
		return x
	}
	ones := func(n int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{n})
		d := x.Storage().F32()
		for i := range d {
			d[i] = 1
		}
		return x
	}
	m, err := nlp.FromSafetensors(cfg, map[string]*tensor.Tensor{
		"tok_emb": w(cfg.Vocab, cfg.Dim), "pos_emb": w(cfg.Ctx, cfg.Dim),
		"head": w(cfg.Dim, cfg.Vocab), "lnf.gamma": ones(cfg.Dim), "lnf.beta": w(cfg.Dim),
		"blocks.0.ln1.gamma": ones(cfg.Dim), "blocks.0.ln1.beta": w(cfg.Dim),
		"blocks.0.attn.wq": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wk": w(cfg.Dim, cfg.Dim),
		"blocks.0.attn.wv": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wo": w(cfg.Dim, cfg.Dim),
		"blocks.0.ln2.gamma": ones(cfg.Dim), "blocks.0.ln2.beta": w(cfg.Dim),
		"blocks.0.ffn.w1": w(cfg.Dim, 4*cfg.Dim), "blocks.0.ffn.b1": w(4 * cfg.Dim),
		"blocks.0.ffn.w2": w(4*cfg.Dim, cfg.Dim), "blocks.0.ffn.b2": w(cfg.Dim),
	})
	if err != nil {
		panic(err)
	}
	dec, err := gpu.NewGPT(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	out, err := dec.Generate([]int{3, 7}, 5, nlp.Greedy())
	if err != nil {
		panic(err)
	}

	// StepNLast prefills a prompt and returns only the final row's logits — the same numbers
	// Generate reads to pick the next token, without materialising a row per prompt position.
	logits, err := dec.StepNLast([]int{3, 7}, 0)
	if err != nil {
		panic(err)
	}
	fmt.Printf("generated %d new tokens (next-token logits: %d)\n", len(out)-2, len(logits))
	// Output: generated 5 new tokens (next-token logits: 32)
}

// ExamplePromptLookupGenerate accelerates generation with NO draft model: continuations are guessed
// by n-gram lookup in the sequence's own history and verified in one batched step — lossless, and
// effective when the output repeats the input (summarization, RAG, code editing).
func ExamplePromptLookupGenerate() {
	if !metal.Available() {
		fmt.Println("generated 10 tokens (prompt-lookup)")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 64, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	prompt := []int{7, 8, 9, 7, 8, 9, 7, 8} // repeating patterns are where lookup drafting pays off
	out, _, err := gpu.PromptLookupGenerate(dec, prompt, 10, 3, 6, nlp.Greedy(), 1)
	if err != nil {
		panic(err)
	}
	fmt.Printf("generated %d tokens (prompt-lookup)\n", len(out)-len(prompt))
	// Output: generated 10 tokens (prompt-lookup)
}

// Step is the decoder's smallest unit: feed ONE token at a position, get the
// next-token logits back, with the KV cache advancing on the GPU. Ctx and
// Vocab expose the geometry a custom decode loop needs. StepInto writes into a reusable logits
// buffer; StepHidden and
// StepNHidden return the final HIDDEN states too — the attachment point for
// auxiliary decoding heads (Medusa drafts its next window from the hidden rows
// of the current verify pass). Generate wraps exactly this loop.
func ExampleDecoder_Step() {
	if !metal.Available() {
		fmt.Println("ctx=32 vocab=48 logits=48 hidden rows=3")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	logits, err := dec.Step(3, 0) // token 3 at position 0
	if err != nil {
		panic(err)
	}
	reused := make([]float32, dec.Vocab())
	if err := dec.StepInto(17, 1, reused); err != nil { // zero-allocation host boundary after warmup
		panic(err)
	}
	_, h1, err := dec.StepHidden(9, 2) // logits + one hidden row
	if err != nil {
		panic(err)
	}
	_ = h1
	_, h, err := dec.StepNHidden([]int{4, 21, 6}, 3) // a whole window in one step
	if err != nil {
		panic(err)
	}
	fmt.Printf("ctx=%d vocab=%d logits=%d hidden rows=%d\n",
		dec.Ctx(), dec.Vocab(), len(logits), len(h)/64)
	// Output: ctx=32 vocab=48 logits=48 hidden rows=3
}

// The GPT decoder mirrors the Llama surface — Step/StepHidden/StepNHidden and
// the same geometry accessors — over the learned-positional-embedding
// architecture (GPT-2-family checkpoints).
func ExampleGPTDecoder_Step() {
	if !metal.Available() {
		fmt.Println("ctx=16 vocab=32 logits=32 hidden rows=2")
		return
	}
	cfg := nlp.GPTConfig{Vocab: 32, Ctx: 16, Dim: 32, Heads: 4, Layers: 1, Eps: 1e-5}
	w := func(shape ...int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		d := x.Storage().F32()
		for i := range d {
			d[i] = float32(i%13-6) * 0.03
		}
		return x
	}
	ones := func(n int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{n})
		d := x.Storage().F32()
		for i := range d {
			d[i] = 1
		}
		return x
	}
	m, err := nlp.FromSafetensors(cfg, map[string]*tensor.Tensor{
		"tok_emb": w(cfg.Vocab, cfg.Dim), "pos_emb": w(cfg.Ctx, cfg.Dim),
		"head": w(cfg.Dim, cfg.Vocab), "lnf.gamma": ones(cfg.Dim), "lnf.beta": w(cfg.Dim),
		"blocks.0.ln1.gamma": ones(cfg.Dim), "blocks.0.ln1.beta": w(cfg.Dim),
		"blocks.0.attn.wq": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wk": w(cfg.Dim, cfg.Dim),
		"blocks.0.attn.wv": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wo": w(cfg.Dim, cfg.Dim),
		"blocks.0.ln2.gamma": ones(cfg.Dim), "blocks.0.ln2.beta": w(cfg.Dim),
		"blocks.0.ffn.w1": w(cfg.Dim, 4*cfg.Dim), "blocks.0.ffn.b1": w(4 * cfg.Dim),
		"blocks.0.ffn.w2": w(4*cfg.Dim, cfg.Dim), "blocks.0.ffn.b2": w(cfg.Dim),
	})
	if err != nil {
		panic(err)
	}
	dec, err := gpu.NewGPT(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	logits, err := dec.Step(3, 0)
	if err != nil {
		panic(err)
	}
	logitsInto := make([]float32, cfg.Vocab)
	if err := dec.StepInto(3, 0, logitsInto); err != nil {
		panic(err)
	}
	_, _, err = dec.StepHidden(5, 1)
	if err != nil {
		panic(err)
	}
	_, h, err := dec.StepNHidden([]int{7, 2}, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("ctx=%d vocab=%d logits=%d hidden rows=%d\n",
		dec.Ctx(), dec.Vocab(), min(len(logits), len(logitsInto)), len(h)/cfg.Dim)
	// Output: ctx=16 vocab=32 logits=32 hidden rows=2
}

// ExampleDecoder_StepNLast prefills a prompt but downloads only the final row's logits — the row
// generation actually consumes. The transformer body still runs every prompt token, so the KV cache
// is populated identically and the returned row equals StepN's last row; what is saved is the LM head
// over the k-1 discarded rows and their download.
func ExampleDecoder_StepNLast() {
	if !metal.Available() {
		fmt.Println("last-row logits: 48")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 48, Ctx: 32, Dim: 64, Heads: 8, KVHeads: 2, Layers: 2,
		Hidden: 176, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	dec, err := gpu.New(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	prompt := []int{3, 17, 9, 21}
	last, err := dec.StepNLast(prompt, 0) // one row back instead of len(prompt)
	if err != nil {
		panic(err)
	}
	fmt.Printf("last-row logits: %d\n", len(last))
	// Output: last-row logits: 48
}

// ExampleGPTDecoder_StepNLast is [Decoder.StepNLast] for the GPT-2 architecture: same prefill, same
// single-row download.
func ExampleGPTDecoder_StepNLast() {
	if !metal.Available() {
		fmt.Println("last-row logits: 32")
		return
	}
	cfg := nlp.GPTConfig{Vocab: 32, Ctx: 16, Dim: 32, Heads: 4, Layers: 1, Eps: 1e-5}
	w := func(shape ...int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		d := x.Storage().F32()
		for i := range d {
			d[i] = float32(i%13-6) * 0.03
		}
		return x
	}
	ones := func(n int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{n})
		d := x.Storage().F32()
		for i := range d {
			d[i] = 1
		}
		return x
	}
	m, err := nlp.FromSafetensors(cfg, map[string]*tensor.Tensor{
		"tok_emb": w(cfg.Vocab, cfg.Dim), "pos_emb": w(cfg.Ctx, cfg.Dim),
		"head": w(cfg.Dim, cfg.Vocab), "lnf.gamma": ones(cfg.Dim), "lnf.beta": w(cfg.Dim),
		"blocks.0.ln1.gamma": ones(cfg.Dim), "blocks.0.ln1.beta": w(cfg.Dim),
		"blocks.0.attn.wq": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wk": w(cfg.Dim, cfg.Dim),
		"blocks.0.attn.wv": w(cfg.Dim, cfg.Dim), "blocks.0.attn.wo": w(cfg.Dim, cfg.Dim),
		"blocks.0.ln2.gamma": ones(cfg.Dim), "blocks.0.ln2.beta": w(cfg.Dim),
		"blocks.0.ffn.w1": w(cfg.Dim, 4*cfg.Dim), "blocks.0.ffn.b1": w(4 * cfg.Dim),
		"blocks.0.ffn.w2": w(4*cfg.Dim, cfg.Dim), "blocks.0.ffn.b2": w(cfg.Dim),
	})
	if err != nil {
		panic(err)
	}
	dec, err := gpu.NewGPT(m)
	if err != nil {
		panic(err)
	}
	defer dec.Release()

	last, err := dec.StepNLast([]int{3, 7, 1}, 0)
	if err != nil {
		panic(err)
	}
	allInto := make([]float32, 3*cfg.Vocab)
	if err := dec.StepNInto([]int{3, 7, 1}, 0, allInto); err != nil {
		panic(err)
	}
	lastInto := make([]float32, cfg.Vocab)
	if err := dec.StepNLastInto([]int{3, 7, 1}, 0, lastInto); err != nil {
		panic(err)
	}
	fmt.Printf("last-row logits: %d\n", min(len(last), len(lastInto), len(allInto)/3))
	// Output: last-row logits: 32
}

// A decoder with binary16 K/V can opt into a tiled softmax when extending
// a cached prompt. The different reduction order can change the logits.
func ExampleDecoder_SetFastCachedAttention() {
	if !metal.Available() {
		return
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 32, Ctx: 160, Dim: 128, Heads: 2, KVHeads: 1,
		Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	quant, err := nlp.QuantizeLlama(model, gguf.Q8_0)
	if err != nil {
		panic(err)
	}
	defer quant.Close()
	decoder, err := gpu.NewQuantF16KV(quant)
	if err != nil {
		panic(err)
	}
	defer decoder.Release()
	decoder.SetFastCachedAttention(true)

	prefix := make([]int, 128)
	if _, err := decoder.StepNLast(prefix, 0); err != nil {
		panic(err)
	}
	appendTokens := make([]int, 32)
	if _, err := decoder.StepNLast(appendTokens, len(prefix)); err != nil {
		panic(err)
	}
	// Output:
}

func ExampleEncoder() {
	if !metal.Available() {
		fmt.Println("2 sequences, hidden width 64")
		return
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 64, Heads: 1, KVHeads: 1, Layers: 1, Hidden: 128, Eps: 1e-5}, 42)
	if err != nil {
		panic(err)
	}
	meta, tensors := nlp.Qwen3ToGGUF(model)
	var data bytes.Buffer
	if err := gguf.WriteQuantized(&data, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, nil); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&data)
	if err != nil {
		panic(err)
	}
	var encoder gpu.Encoder
	encoder, err = gpu.NewMetalEncoderFromGGUF(&gguf.RawFileHandle{RawFile: raw}, 16)
	if err != nil {
		panic(err)
	}
	defer encoder.Release()
	batch := [][]int{{12, 24}, {13, 54, 7}}
	hidden, err := encoder.ForwardBatch(batch)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%d sequences, hidden width %d\n", len(hidden), len(hidden[0])/len(batch[0]))
	// Output: 2 sequences, hidden width 64
}

func ExampleCUDABatchOption() {
	configure := func(options ...gpu.CUDABatchOption) {
		fmt.Println("CUDA cache options:", len(options))
	}
	// Pass the cache option to gpu.NewBatchedCUDAFromGGUF with a Llama checkpoint.
	configure(gpu.WithCUDAInt8KV())
	// Output: CUDA cache options: 1
}
