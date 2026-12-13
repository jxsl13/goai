//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// TestQuantQwen35Metal checks batched prefill and decode on Metal against
// the host reference over enough tokens to cycle the conv window, grow the
// recurrent state and attend over several cached keys.
func TestQuantQwen35Metal(t *testing.T) {
	testQuantQwen35Metal(t, testutil.WriteQwen35GGUF)
}

func TestQuantQwen35MoEMetal(t *testing.T) {
	testQuantQwen35Metal(t, testutil.WriteQwen35MoEGGUF)
}

func testQuantQwen35Metal(t *testing.T, fixture func(testing.TB) string) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(fixture(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ref, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	if ref.Layers[0].MoE != nil {
		// Long enough to reach the grouped expert path as well as indexed decode.
		for i := len(tokens); i < 40; i++ {
			tokens = append(tokens, (i*13+1)%ref.Config.Vocab)
		}
	}
	dec, err := NewMetalFromGGUF(raw, max(32, len(tokens)))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	ctx := nlp.NewQuantProjectionContext(ref.Out)
	st := ref.NewDecodeState()
	want := make([][]float32, len(tokens))
	for i, token := range tokens {
		if want[i], err = ref.DecodeStep(ctx, st, token); err != nil {
			t.Fatal(err)
		}
	}
	vocab := len(want[0])
	check := func(t *testing.T, pos int, got []float32) {
		t.Helper()
		var maxDiff, scale float64
		for i, w := range want[pos] {
			maxDiff = max(maxDiff, math.Abs(float64(got[i]-w)))
			scale = max(scale, math.Abs(float64(w)))
		}
		// The GPU path stores keys and values in binary16 and quantizes
		// activations differently, so allow 1% of the logit range.
		if maxDiff > 0.01*max(scale, 1) {
			t.Fatalf("pos %d: max logit difference %g (scale %g)", pos, maxDiff, scale)
		}
	}

	// Each schedule splits the sequence into prompt chunks and then decodes
	// one token at a time. Running them back to back also checks that
	// position zero resets the recurrent state. Chunks of 2 are shorter
	// than the conv window and even, which takes the sequential fallback.
	for _, chunks := range [][]int{
		{1},
		{len(tokens)},
		{5, 4, 2, 1},
		{2, 3, 6},
		{8, 1},
	} {
		t.Run(fmt.Sprint(chunks), func(t *testing.T) {
			pos := 0
			for _, n := range chunks {
				got, err := dec.StepN(tokens[pos:pos+n], pos)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n {
					check(t, pos+i, got[i*vocab:(i+1)*vocab])
				}
				pos += n
			}
			for ; pos < len(tokens); pos++ {
				got, err := dec.Step(tokens[pos], pos)
				if err != nil {
					t.Fatal(err)
				}
				check(t, pos, got)
			}
		})
	}
	// The last-row prefill skips the final feed-forward rows it does not need.
	got, err := dec.StepNLast(tokens[:7], 0)
	if err != nil {
		t.Fatal(err)
	}
	check(t, 6, got)
}

func TestQuantQwen35ConcurrentDecodeParity(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.ops.newDecodeRecorder == nil {
		t.Fatal("Qwen3.5 did not select a decode recorder")
	}
	previous := metal.SetConcurrentDecodeRecorder(false)
	defer metal.SetConcurrentDecodeRecorder(previous)

	prompt := []int{3, 17, 42, 5, 63}
	tokens := []int{29, 11, 8, 50, 21, 34, 2, 60}
	record := func(concurrent bool) [][]float32 {
		t.Helper()
		metal.SetConcurrentDecodeRecorder(concurrent)
		if _, err := d.StepNLast(prompt, 0); err != nil {
			t.Fatal(err)
		}
		logits := make([][]float32, len(tokens))
		for i, token := range tokens {
			logits[i], err = d.Step(token, len(prompt)+i)
			if err != nil {
				t.Fatal(err)
			}
		}
		return logits
	}
	want, got := record(false), record(true)
	for i := range want {
		if !slices.Equal(got[i], want[i]) {
			t.Fatalf("concurrent decode changed logits at position %d", len(prompt)+i)
		}
	}
}

func TestQuantQwen35Q8KV(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35Q8KV())
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	kv := d.blocks[3].kC.(interface{ ByteLen() int })
	wantBytes := 32 * d.kvDim * 17 / 16
	if d.kvStorage != kvQ8 || kv.ByteLen() != wantBytes {
		t.Fatalf("cache storage %v, %d bytes; want Q8 with %d bytes", d.kvStorage, kv.ByteLen(), wantBytes)
	}
	prompt := []int{3, 17, 42, 5, 63, 0, 29}
	if _, err := d.StepNLast(prompt, 0); err != nil {
		t.Fatal(err)
	}
	out, err := d.Step(11, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range out {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("Q8 KV produced non-finite logits")
		}
	}
}

func TestQuantQwen38PackedMetal(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	open := func(packed bool) *Decoder {
		t.Helper()
		raw, err := gguf.OpenRawModel(testutil.WriteQwen38GGUF(t, packed))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { raw.Close() })
		d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(4))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		return d
	}
	split, packed := open(false), open(true)
	if packed.qwen35.step.z != nil || packed.blocks[0].dnet.z != nil {
		t.Fatal("packed gate should use the trailing projection band in place")
	}
	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	// Batches of four and three exercise strided history copies, including
	// an in-place update. The decode steps then consume that history.
	run := func(d *Decoder) []float32 {
		t.Helper()
		logits, err := d.StepN(tokens[:7], 0)
		if err != nil {
			t.Fatal(err)
		}
		for pos := 7; pos < len(tokens); pos++ {
			row, err := d.Step(tokens[pos], pos)
			if err != nil {
				t.Fatal(err)
			}
			logits = append(logits, row...)
		}
		return logits
	}
	want, got := run(split), run(packed)
	for i, w := range want {
		if !(math.Abs(float64(got[i]-w)) <= 1e-4*max(1, math.Abs(float64(w)))) {
			t.Fatalf("logit %d: packed %g, split %g", i, got[i], w)
		}
	}
}

func TestQuantQwen35ChunkedPrefill(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	newDecoder := func(rows int) *Decoder {
		t.Helper()
		d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(rows))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		return d
	}
	prompt := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	whole, chunked := newDecoder(len(prompt)), newDecoder(4)
	check := func(want, got []float32) {
		t.Helper()
		if len(want) != len(got) {
			t.Fatalf("got %d logits, want %d", len(got), len(want))
		}
		for i, w := range want {
			if !(math.Abs(float64(w-got[i])) <= 1e-4*max(1, math.Abs(float64(w)))) {
				t.Fatalf("logit %d: got %g, want %g", i, got[i], w)
			}
		}
	}
	read := func(logits []float32, err error) []float32 {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return logits
	}
	check(read(whole.StepN(prompt, 0)), read(chunked.StepN(prompt, 0)))
	if chunked.fullScratch.rows != 4 {
		t.Fatalf("prefill scratch grew to %d rows, want 4", chunked.fullScratch.rows)
	}
	check(read(whole.StepNLast(prompt, 0)), read(chunked.StepNLast(prompt, 0)))
	check(read(whole.Step(9, len(prompt))), read(chunked.Step(9, len(prompt))))
	if err := chunked.prefillCache(prompt); err != nil {
		t.Fatal(err)
	}
	read(whole.StepNLast(prompt, 0))
	check(read(whole.Step(9, len(prompt))), read(chunked.Step(9, len(prompt))))
}

func TestQuantQwen35RejectsRewind(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	newDecoder := func() *Decoder {
		d, err := NewQuantQwen35MetalFromGGUF(raw, 32)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	a, b := newDecoder(), newDecoder()
	defer a.Release()
	defer b.Release()
	prompt := []int{3, 17, 42, 5, 63, 0, 29}
	for _, d := range []*Decoder{a, b} {
		if _, err := d.StepNLast(prompt, 0); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Step(11, len(prompt)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := a.Step(50, len(prompt)); err == nil {
		t.Fatal("single-token rewind succeeded")
	}
	if _, err := a.StepN([]int{50, 21, 34}, len(prompt)); err == nil {
		t.Fatal("batched rewind succeeded")
	}
	if _, err := a.Step(50, len(prompt)+2); err == nil {
		t.Fatal("step skipped a position")
	}
	got, err := a.Step(50, len(prompt)+1)
	if err != nil {
		t.Fatal(err)
	}
	want, err := b.Step(50, len(prompt)+1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("rejected steps changed recurrent state")
	}
}

func TestQuantQwen35GreedySpeculation(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	draft, err := NewQuantQwen35MetalFromGGUF(raw, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer draft.Release()
	prompt := []int{3, 17, 42, 5, 63, 0, 29, 3, 17, 42, 5, 63, 0, 29}
	want, err := d.Generate(prompt, 16, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	lookup, lookupStats, err := PromptLookupGenerate(d, prompt, 16, 1, 4, nlp.Greedy(), 1)
	if err != nil || !slices.Equal(lookup, want) {
		t.Fatalf("prompt lookup returned %v, %v; want %v", lookup, err, want)
	}
	if lookupStats.Proposed != 0 {
		t.Fatalf("prompt lookup verified a draft on the low-acceptance fixture: %+v", lookupStats)
	}
	generated, err := d.Generate(prompt, 16, nlp.Greedy(), WithPromptLookup())
	if err != nil || !slices.Equal(generated, want) || d.qwen35.nextPos != len(want) {
		t.Fatalf("opt-in generation returned %v at position %d, error %v; want %v", generated, d.qwen35.nextPos, err, want)
	}
	spec, specStats, err := SpeculativeGenerate(d, draft, prompt, 16, 4, nlp.Greedy(), 1)
	if err != nil || !slices.Equal(spec, want) {
		t.Fatalf("speculation returned %v, %v; want %v", spec, err, want)
	}
	if specStats.Accepted == 0 {
		t.Fatalf("speculative decoding did not accept a proposal: %+v", specStats)
	}
	wrong := fixedSpeculativeDraft{Stepper: draft, token: (want[len(prompt)+1] + 1) % d.Vocab()}
	spec, specStats, err = SpeculativeGenerate(d, wrong, prompt, 16, 4, nlp.Greedy(), 1)
	if err != nil || !slices.Equal(spec, want) || specStats.Proposed <= specStats.Accepted {
		t.Fatalf("speculation with a wrong draft returned %v, %+v, %v; want %v with a rejection", spec, specStats, err, want)
	}
	if spec, stats, err := SpeculativeGenerate(d, draft, prompt, 16, 4, nlp.Greedy(), 1,
		nlp.WithTokenCallback(func(token int) bool { return token == want[len(prompt)+1] })); err != nil ||
		!slices.Equal(spec, want[:len(prompt)+2]) || stats.Proposed == 0 ||
		d.qwen35.nextPos != len(prompt)+1 || draft.qwen35.nextPos != len(prompt)+1 {
		t.Fatalf("early stop from a Qwen window returned %v, %+v, %v; target/draft pos %d/%d",
			spec, stats, err, d.qwen35.nextPos, draft.qwen35.nextPos)
	}
}

type fixedSpeculativeDraft struct {
	Stepper
	token int
}

func (d fixedSpeculativeDraft) Step(_, _ int) ([]float32, error) {
	logits := make([]float32, d.Vocab())
	logits[d.token] = 1
	return logits, nil
}
