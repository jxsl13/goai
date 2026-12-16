package nlp_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func tinyQuantLlama(t *testing.T) *nlp.QuantLlama {
	t.Helper()
	m, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 12, Ctx: 16, Dim: 32, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 32, Eps: 1e-5, RopeBase: 10000,
	}, 7)
	if err != nil {
		t.Fatal(err)
	}
	q, err := nlp.QuantizeLlama(m, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	return q
}

// §V3 (§T152): a KV-cache decode of the quantized model matches its full Forward — DecodeStep
// over the prompt yields the same last-token logits as Forward(prompt)'s last row (the
// incremental single-query attention over the cache is the same math as full causal attention).
// On this host the projections run on the Metal GPU (QuantLinear), so this is quantized decode on
// the GPU. Measured bit-identical; a small tol guards f32 reassociation on other hardware.
func TestQuantLlamaDecodeMatchesForward(t *testing.T) {
	q := tinyQuantLlama(t)
	prompt := []int{1, 3, 2, 5, 4}

	full, err := q.Forward(backend.NewContext(), prompt)
	if err != nil {
		t.Fatal(err)
	}
	seq, vocab := full.Shape()[0], full.Shape()[1]

	ctx := backend.NewContext()
	cache := q.NewCache()
	var last = full
	for pos, tok := range prompt {
		if last, err = q.DecodeStep(ctx, cache, tok, pos); err != nil {
			t.Fatal(err)
		}
	}
	if cache.Len() != seq {
		t.Errorf("cache length %d, want %d", cache.Len(), seq)
	}
	for j := range vocab {
		if got, want := last.AtF64(0, j), full.AtF64(seq-1, j); math.Abs(got-want) > 1e-4*math.Max(1, math.Abs(want)) {
			t.Errorf("decode logit[%d] = %.7g, full-Forward %.7g", j, got, want)
		}
	}
}

func TestQuantLlamaGenerateUsesBackend(t *testing.T) {
	q := tinyQuantLlama(t)
	for _, prompt := range [][]int{{2}, {2, 7}} {
		be := &countingBackend{name: offloadFastName, delegate: backend.Reference()}
		if _, err := q.Generate(prompt, 1, nlp.Greedy(), nlp.WithBackend(be)); err != nil {
			t.Fatal(err)
		}
		if be.calls.Load() == 0 {
			t.Fatalf("no backend calls for prompt %v", prompt)
		}
	}
}

type retainingQuantSampler struct {
	nlp.TokenSampler
	first, saved []float64
}

func (s *retainingQuantSampler) SampleWithHistory(logits []float64, history []int) int {
	if s.first == nil {
		s.first, s.saved = logits, slices.Clone(logits)
	}
	return s.TokenSampler.SampleWithHistory(logits, history)
}

func TestQuantLlamaCPUQ8KLogitsOwnership(t *testing.T) {
	be, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("CPUQ8K unavailable")
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 256, Ctx: 16, Dim: 256, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000,
	}, 7)
	if err != nil {
		t.Fatal(err)
	}
	q, err := nlp.QuantizeLlama(model, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()

	sampler := &retainingQuantSampler{TokenSampler: nlp.Greedy()}
	if _, err := q.Generate([]int{1, 2}, 4, sampler, nlp.WithBackend(be)); err != nil {
		t.Fatal(err)
	}
	if sampler.first == nil || !slices.Equal(sampler.first, sampler.saved) {
		t.Fatal("later generation steps changed the sampler's first logits")
	}

	step := q.NewDecoder(backend.NewContext().WithBackend(be))
	first, err := step(1)
	if err != nil {
		t.Fatal(err)
	}
	saved := slices.Clone(first.Storage().F32())
	for _, token := range []int{2, 5, 6} {
		next, err := step(token)
		if err != nil {
			t.Fatal(err)
		}
		if next.Storage() == first.Storage() || !slices.Equal(first.Storage().F32(), saved) {
			t.Fatal("later decoder steps changed the caller-owned logits")
		}
	}
}

// §V3 (§T152): greedy Generate on the quantized model is deterministic and consistent — the first
// generated token equals the argmax of Forward(prompt)'s last row, the output is prompt+maxNew and
// stays within the context window and vocab.
func TestQuantLlamaGenerateGreedy(t *testing.T) {
	q := tinyQuantLlama(t)
	prompt := []int{2, 7, 0, 4}

	full, err := q.Forward(backend.NewContext(), prompt)
	if err != nil {
		t.Fatal(err)
	}
	seq, vocab := full.Shape()[0], full.Shape()[1]
	wantFirst := 0
	for j := 1; j < vocab; j++ {
		if full.AtF64(seq-1, j) > full.AtF64(seq-1, wantFirst) {
			wantFirst = j
		}
	}

	const maxNew = 6
	out, err := q.Generate(prompt, maxNew, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != len(prompt)+maxNew {
		t.Fatalf("Generate returned %d tokens, want %d", len(out), len(prompt)+maxNew)
	}
	if out[len(prompt)] != wantFirst {
		t.Errorf("first generated token %d, want argmax %d", out[len(prompt)], wantFirst)
	}
	ctx, cache := backend.NewContext(), q.NewCache()
	var sequential *tensor.Tensor
	for pos, token := range prompt {
		sequential, err = q.DecodeStep(ctx, cache, token, pos)
		if err != nil {
			t.Fatal(err)
		}
	}
	for pos := len(prompt); pos < len(out); pos++ {
		want := 0
		for token := 1; token < vocab; token++ {
			if sequential.AtF64(0, token) > sequential.AtF64(0, want) {
				want = token
			}
		}
		if out[pos] != want {
			t.Fatalf("generated token at position %d = %d, sequential prefill wanted %d", pos, out[pos], want)
		}
		sequential, err = q.DecodeStep(ctx, cache, want, pos)
		if err != nil {
			t.Fatal(err)
		}
	}
}

type quantLlamaFirstSample struct {
	nlp.TokenSampler
	logits []float64
}

func (s *quantLlamaFirstSample) SampleWithHistory(logits []float64, history []int) int {
	if s.logits == nil {
		s.logits = slices.Clone(logits)
	}
	return s.TokenSampler.SampleWithHistory(logits, history)
}

func TestQuantLlamaSingleTokenStatelessPrefill(t *testing.T) {
	model := tinyQuantLlama(t)
	prompt := []int{2, 7, 0, 4}
	single := &quantLlamaFirstSample{TokenSampler: nlp.Greedy()}
	multiple := &quantLlamaFirstSample{TokenSampler: nlp.Greedy()}
	one, err := model.Generate(prompt, 1, single)
	if err != nil {
		t.Fatal(err)
	}
	two, err := model.Generate(prompt, 2, multiple)
	if err != nil {
		t.Fatal(err)
	}
	if len(one) != len(prompt)+1 || len(two) != len(prompt)+2 ||
		!slices.Equal(one, two[:len(one)]) || !slices.Equal(single.logits, multiple.logits) {
		t.Fatal("single-token prefill differs from the first cached sample")
	}
}

type appendOnlyTestCPU struct {
	backend.Backend
	fail    bool
	created int
}

func (b *appendOnlyTestCPU) NewAppendOnlyAttention(dt tensor.Dtype) (backend.Kernel, bool) {
	kernel, ok := b.Kernel(backend.OpMHA, dt)
	if !ok {
		return nil, false
	}
	b.created++
	previous := 0
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		rows := in[1].Shape()[0]
		if rows <= previous {
			return nil, fmt.Errorf("non-growing test prefix: %d after %d", rows, previous)
		}
		previous = rows
		if b.fail {
			b.fail = false
			return nil, fmt.Errorf("injected cache failure")
		}
		return kernel(ctx, in, attrs)
	}, true
}

func TestQuantLlamaOwnedDecoder(t *testing.T) {
	m := tinyQuantLlama(t)
	cpu, _ := backend.Get(backend.CPU)
	p := &appendOnlyTestCPU{Backend: cpu}
	ctx := backend.NewContext().WithBackend(p)
	step, another := m.NewDecoder(ctx), m.NewDecoder(ctx)
	if p.created != 2*len(m.Blocks) {
		t.Fatal("expected a separate kernel for every layer and sequence")
	}
	control := m.NewCache()
	var first *tensor.Tensor
	var saved []float32
	for i, token := range []int{1, 3, 7, 2, 4} {
		if i == 2 {
			p.fail = true
			if _, err := step(token); err == nil {
				t.Fatal("expected injected failure")
			}
			if _, err := step(m.Config.Vocab); err == nil {
				t.Fatal("expected invalid token failure")
			}
		}
		want, err := m.DecodeStep(ctx, control, token, i)
		if err != nil {
			t.Fatal(err)
		}
		got, err := step(token)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
			t.Fatalf("different logits after step %d", i)
		}
		if i == 0 {
			first = got
			saved = slices.Clone(got.Storage().F32())
		}
	}
	independent, err := another(1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(independent.Storage().F32(), saved) || !slices.Equal(first.Storage().F32(), saved) {
		t.Fatal("decoder outputs or sequence state were shared")
	}
}

func TestQuantLlamaGenerateWithEmbeddings(t *testing.T) {
	q := tinyQuantLlama(t)
	defer q.Close()
	tokens := []int{1, 2, 3, 4, 5}
	want, err := q.Generate(tokens, 6, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	for _, span := range [][2]int{{0, 5}, {1, 4}, {4, 5}, {0, 1}} {
		lo, hi := span[0], span[1]
		rows, err := q.TokEmb.Slice(0, lo+1, hi+1)
		if err != nil {
			t.Fatal(err)
		}
		got, err := q.GenerateWithEmbeddings(tokens[:lo], tokens[hi:], rows, 6, nil)
		if err != nil || !slices.Equal(got, want[len(tokens):]) {
			t.Fatalf("span %v: got %v, %v; want %v", span, got, err, want[len(tokens):])
		}
	}
	for _, bad := range []*tensor.Tensor{nil, tensor.New(tensor.F32, tensor.Shape{2, 13}), tensor.New(tensor.F32, tensor.Shape{16, 32})} {
		if _, err := q.GenerateWithEmbeddings(tokens, nil, bad, 1, nil); err == nil {
			t.Fatal("accepted invalid embedding span")
		}
	}
}
