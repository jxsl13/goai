//go:build darwin && cgo

package gpu

import (
	"errors"
	"math"
	"runtime"
	"slices"
	"testing"
	"weak"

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

// Keep the GGUF open and the GPU decoder live while collecting the
// temporary CPU model. Its mapped embedding must still gather the same rows.
func TestQwen35MetalEmbeddingLifetime(t *testing.T) {
	dev, err := metalFactory()
	if err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int{3, 17, 5}
	want := make([]float32, len(ids)*model.Config.Dim)
	if err := model.TokEmb.GatherRowsF32(want, ids); err != nil {
		t.Fatal(err)
	}
	parsed := weak.Make(model)
	d, err := newQwen35Decoder(model, 32, 1, newMetalDecoderOps(dev), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	model = nil
	runtime.GC()
	if parsed.Value() != nil {
		t.Fatal("GPU decoder still retains the parsed CPU model")
	}
	if d.mappedEmbed.Shape == nil {
		t.Fatal("missing mapped embedding")
	}
	got := make([]float32, len(want))
	if err := d.gatherEmbeddings(got, ids); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("embedding rows changed after collecting the parsed model")
	}
}

func TestQuantQwen35MoEMetal(t *testing.T) {
	testQuantQwen35Metal(t, testutil.WriteQwen35MoEGGUF)
}

func testQuantQwen35Metal(t *testing.T, fixture func(testing.TB) string) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	testQuantQwen35Decoder(t, fixture, func(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
		return NewMetalFromGGUF(raw, limit)
	})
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

// Resident verification must reduce each chunk before the next chunk
// reuses its vocabulary buffer.
func TestQuantQwen35ChunkedGreedyRows(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(4))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	tokens := []int{1, 2, 3, 4, 5, 6, 7, 8, 2, 3}
	all, err := d.StepN(tokens, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]int32, len(tokens))
	if ok, err := d.stepGreedyWindow(tokens, 0, got); !ok || err != nil {
		t.Fatalf("used=%t, error=%v", ok, err)
	}
	for i, index := range got {
		row := all[i*d.v : (i+1)*d.v]
		if want := slices.Index(row, slices.Max(row)); int(index) != want {
			t.Fatalf("row %d: index %d, want %d", i, index, want)
		}
	}
	invalid := slices.Clone(tokens)
	invalid[len(invalid)-1] = d.v
	before := d.qwen35.nextPos
	if _, err := d.stepGreedyWindow(invalid, 0, got); err == nil || d.qwen35.nextPos != before {
		t.Fatalf("invalid tail: error %v, position %d, want %d", err, d.qwen35.nextPos, before)
	}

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

func TestQuantQwen35MetalMTP(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		name  string
		write func(testing.TB) string
		dim   int
	}{
		{"dense", testutil.WriteQwen35GGUF, testutil.Qwen35Fixture.Dim},
		{"routed", testutil.WriteQwen35MoEGGUF, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := gguf.OpenRawModel(tc.write(t))
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, tc.dim); err != nil {
				t.Fatal(err)
			}
			d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(2))
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			prompt := []int{3, 17, 42, 5, 63, 0, 29}
			want, err := d.Generate(prompt, 8, nlp.Greedy())
			if err != nil {
				t.Fatal(err)
			}
			for range 2 {
				var seen []int
				got, err := d.Generate(prompt, 8, nlp.Greedy(), nlp.WithMTP(), nlp.WithTokenCallback(func(token int) bool {
					seen = append(seen, token)
					return len(seen) == 5
				}))
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want[:len(prompt)+5]) || !slices.Equal(seen, got[len(prompt):]) || d.qwen35.mtp == nil {
					t.Fatalf("generated %v and observed %v, want %v", got, seen, want[:len(prompt)+5])
				}
			}
			t.Run("prefix", func(t *testing.T) { testQwen35MTPPrefix(t, raw, d, prompt) })
		})
	}
}

func testQwen35MTPPrefix(t *testing.T, raw *gguf.RawFileHandle, cold *Decoder, prompt []int) {
	t.Helper()
	d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35PrefillChunkSize(2), WithQwen35PrefixCache(2))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	check := func(ids []int, opts ...nlp.GenerateOption) {
		t.Helper()
		got, err := d.Generate(ids, 8, nlp.Greedy(), opts...)
		if err != nil {
			t.Fatal(err)
		}
		want, err := cold.Generate(ids, 8, nlp.Greedy(), opts...)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("cached generation %v, cold %v", got, want)
		}
	}
	equalRows := func(a, b buffer, count int) {
		t.Helper()
		x, y := make([]float32, count), make([]float32, count)
		if err := a.DownloadF32(x); err != nil {
			t.Fatal(err)
		}
		if err := b.DownloadF32(y); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(x, y) {
			t.Fatal("restored device values differ from cold MTP")
		}
	}
	first := nlp.WithTokenCallback(func(int) bool { return true })
	check(prompt, nlp.WithMTP(), first)
	p := d.qwen35.prefix
	if len(p.entries) != 2 {
		t.Fatalf("saved %d checkpoints, want 2", len(p.entries))
	}
	branch, tip := p.entries[0], p.entries[1]
	if !tip.hasLogits {
		t.Fatal("incomplete MTP tip")
	}
	// The draft's working residual can be overwritten or reallocated between calls.
	d.qwen35.mtp.hidden.release()
	check(prompt, nlp.WithMTP(), first)
	if p.entries[1] != tip {
		t.Fatal("exact repeat recomputed the MTP tip")
	}
	equalRows(d.logits.b, cold.logits.b, d.v)
	equalRows(d.qwen35.mtp.hidden.b, cold.qwen35.mtp.hidden.b, d.d)

	sibling := slices.Clone(prompt)
	sibling[len(sibling)-1] = 7
	check(sibling, nlp.WithMTP())
	if tip.owner != nil || p.entries[0] != branch {
		t.Fatal("branch did not reuse the intermediate checkpoint")
	}
	equalRows(d.qwen35.mtp.draft.logits.b, cold.qwen35.mtp.draft.logits.b, d.v)
	equalRows(d.fullLogits.b, cold.fullLogits.b, 2*d.v)

	mtpTip := p.entries[1]
	check(sibling)
	plainTip := p.entries[1]
	if mtpTip.owner != nil {
		t.Fatal("ordinary prefill reused an MTP checkpoint")
	}
	check(sibling, nlp.WithMTP())
	if plainTip.owner != nil {
		t.Fatal("MTP reused an ordinary checkpoint")
	}
	equalRows(d.qwen35.mtp.draft.logits.b, cold.qwen35.mtp.draft.logits.b, d.v)
	equalRows(d.fullLogits.b, cold.fullLogits.b, 2*d.v)

	// A target chunk can finish before the draft append fails. No
	// checkpoint from that interrupted pass can be used on retry.
	draft := d.qwen35.mtp.draft
	record := draft.ops.newRecorder
	failed := errors.New("draft prefill interrupted")
	draft.ops.newRecorder = func() (recorder, error) { return nil, failed }
	_, err = d.Generate(prompt, 8, nlp.Greedy(), nlp.WithMTP())
	draft.ops.newRecorder = record
	if !errors.Is(err, failed) || len(p.entries) != 0 {
		t.Fatalf("interrupted draft: error %v, %d checkpoints", err, len(p.entries))
	}
	check(prompt, nlp.WithMTP())
	equalRows(d.qwen35.mtp.draft.logits.b, cold.qwen35.mtp.draft.logits.b, d.v)

}

func TestQuantQwen35MetalMTPPairCommit(t *testing.T) {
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
	if err := d.allocQwen35Pair(); err != nil {
		t.Fatal(err)
	}
	hidden, err := d.ops.scratchBuffer(3 * d.d)
	if err != nil {
		t.Fatal(err)
	}
	defer hidden.Release()
	prompt, pair := []int{3, 17, 42, 5, 63}, []int{29, 11}
	for _, count := range []int{1, 2} {
		if _, err := d.StepNLast(prompt, 0); err != nil {
			t.Fatal(err)
		}
		for i, token := range pair[:count] {
			if _, err := d.Step(token, len(prompt)+i); err != nil {
				t.Fatal(err)
			}
		}
		want, err := d.Step(9, len(prompt)+count)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := d.StepNLast(prompt, 0); err != nil {
			t.Fatal(err)
		}
		if err := d.runPrefillChunk(pair, len(prompt), false, false, prefillResult{capture: &qwen35Capture{hidden: hidden, verifyPair: true}}); err != nil {
			t.Fatal(err)
		}
		d.commitQwen35Pair(len(prompt)+count, count-1)
		got, err := d.Step(9, len(prompt)+count)
		if err != nil {
			t.Fatal(err)
		}
		for i, w := range want {
			if math.Abs(float64(got[i]-w)) > 1e-4*max(1, math.Abs(float64(w))) {
				t.Fatalf("commit %d logit %d: got %g, want %g", count, i, got[i], w)
			}
		}
	}
}

// Compare the packed gate with the portable recorder sequence after a
// larger prompt left inactive rows in the query and attention buffers.
func TestQwen35PackedGateMatchesPortable(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const heads, width, rows, capacity = 2, 32, 3, 7
	const dim = heads * width
	newBuffer := func(n int) *bufSlot {
		t.Helper()
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(i*17%43-21) / 8
		}
		b, err := metal.NewDeviceBufferF32(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return &bufSlot{b: b}
	}
	s := qwen35Scratch{qg: newBuffer(capacity * dim * 2).b}
	layer := block{wo: f32Linear{w: newBuffer(dim * dim).b, k: dim, n: dim}}
	run := func(packed bool) []float32 {
		t.Helper()
		d := Decoder{
			d: dim, h: heads, dk: width, qDim: dim,
			q: newBuffer(capacity * dim), attn: newBuffer(capacity * dim),
			dx: newBuffer(capacity * dim), ao: newBuffer(capacity * dim),
		}
		r, err := (metal.Backend{}).NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		if !packed {
			r = struct{ recorder }{r}
		}
		if err := d.recordQwen35AttentionOutput(r, s, layer, rows); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, capacity*dim)
		if err := d.attn.b.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return out[:rows*dim]
	}
	want, got := run(false), run(true)
	for i, v := range got {
		if math.IsNaN(float64(v)) || math.Abs(float64(v-want[i])) > 1e-6 {
			t.Fatalf("element %d: packed %g, portable %g", i, v, want[i])
		}
	}
}

func TestQwen35CPUExpertPlacement(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, layers := range [][]int{nil, {0}, {0, 1, 2, 3}, {1, 3}} {
		d, err := NewQuantQwen35MetalFromGGUF(raw, 32, WithQwen35CPUExperts(layers), WithQwen35Q8KV())
		if err != nil {
			t.Fatal(err)
		}
		for i, b := range d.blocks {
			host := slices.Contains(layers, i)
			if (b.hostMoE != nil) != host || (b.moeBank != nil) == host || b.moeShared.wG == nil {
				t.Fatalf("layer %d: unexpected placement for CPU layers %v", i, layers)
			}
		}
		if len(layers) > 0 && d.ops.asyncEncode {
			t.Fatal("host execution staged unknown tokens")
		}
		if _, err := d.StepNLast([]int{1, 2, 3}, 0); err != nil {
			t.Fatal(err)
		}
		if _, err := d.Step(7, 3); err != nil {
			t.Fatal(err)
		}
		d.Release()
	}
}
