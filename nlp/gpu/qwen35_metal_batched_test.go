//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestBatchedQwen35Metal(t *testing.T) {
	testBatchedQwen35Metal(t, testutil.WriteQwen35GGUF, []int{1, 2, 4, 8})
}

func TestBatchedQwen35MoEMetal(t *testing.T) {
	testBatchedQwen35Metal(t, testutil.WriteQwen35MoEGGUF, []int{2})
}

func TestBatchedQwen35CPUExperts(t *testing.T) {
	for _, layers := range [][]int{{0}, {0, 1}, {0, 1, 2, 3}, {1, 3}} {
		t.Run(fmt.Sprintf("host-%d", layers), func(t *testing.T) {
			testBatchedQwen35Metal(t, testutil.WriteQwen35MoEGGUF, []int{1, 2}, WithMetalCPUExperts(layers), WithMetalKVPoolTokens(128))
		})
	}
}

func testBatchedQwen35Metal(t *testing.T, fixture func(testing.TB) string, sizes []int, options ...MetalBatchOption) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(fixture(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, n := range sizes {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			batch, err := NewBatchedMetalFromGGUF(raw, n, 24, options...)
			if err != nil {
				t.Fatal(err)
			}
			defer batch.Close()
			active := make([]gpudecode.BatchSequence, n)
			serial := make([]*Decoder, n)
			prompts, tokens := make([][]int32, n), make([]int32, n)
			for i := range n {
				active[i] = batch.NewSequence()
				if active[i] == nil {
					t.Fatalf("no sequence for slot %d", i)
				}
				defer active[i].Release()
				serial[i], err = NewQuantQwen35MetalFromGGUF(raw, 24)
				if err != nil {
					t.Fatal(err)
				}
				defer serial[i].Release()
				prompt := make([]int, 1+i%5)
				for j := range prompt {
					prompt[j] = (5 + 13*i + 3*j) % testutil.Qwen35Fixture.Vocab
					prompts[i] = append(prompts[i], int32(prompt[j]))
				}
				logits, err := serial[i].StepNLast(prompt, 0)
				if err != nil {
					t.Fatal(err)
				}
				tokens[i] = int32(sampling.Argmax(logits))
			}
			initial, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts)
			if err != nil {
				t.Fatal(err)
			}
			for i, token := range initial {
				if token != tokens[i] || active[i].Len() != len(prompts[i]) {
					t.Fatalf("sequence %d prefill returned %d at length %d, want %d at length %d",
						i, token, active[i].Len(), tokens[i], len(prompts[i]))
				}
			}
			for step := range 5 {
				// Reorder slots to catch recurrence keyed on batch rows instead of slots.
				ordered := make([]gpudecode.BatchSequence, n)
				input := make([]int32, n)
				for i := range n {
					slot := (i + step) % n
					ordered[i], input[i] = active[slot], tokens[slot]
				}
				logits, err := batch.Logits(ordered, input)
				if err != nil {
					t.Fatal(err)
				}
				data := make([]float32, logits.Rows()*logits.Cols())
				err = logits.DownloadF32(data)
				logits.Free()
				if err != nil {
					t.Fatal(err)
				}
				for i, seq := range ordered {
					slot := (i + step) % n
					pos := seq.Len() - 1
					want, err := serial[slot].Step(int(input[i]), pos)
					if err != nil {
						t.Fatal(err)
					}
					row := data[i*len(want):][:len(want)]
					for j, v := range want {
						if !(math.Abs(float64(row[j]-v)) <= 0.01*max(1, math.Abs(float64(v)))) {
							t.Fatalf("step %d slot %d logit %d: got %g, standalone %g", step, slot, j, row[j], v)
						}
					}
					tokens[slot] = int32(sampling.Argmax(want))
					if got := int32(sampling.Argmax(row)); got != tokens[slot] {
						t.Fatalf("step %d slot %d: got token %d, standalone %d", step, slot, got, tokens[slot])
					}
				}
			}
			active[0].Release()
			reused := batch.NewSequence()
			if reused == nil || reused.Len() != 0 {
				t.Fatal("released slot could not be reused at position zero")
			}
			defer reused.Release()
			if _, err := batch.Decode(active[:1], []int32{9}); err == nil {
				t.Fatal("stale handle was accepted")
			}
			// Compare a reset slot and, when available, an untouched continuing slot.
			slots, input := []gpudecode.BatchSequence{reused}, []int32{9}
			if n > 1 {
				slots, input = append(slots, active[1]), append(input, tokens[1])
			}
			got, err := batch.Decode(slots, input)
			if err != nil {
				t.Fatal(err)
			}
			for i, token := range got {
				want, err := serial[i].Step(int(input[i]), slots[i].Len()-1)
				if err != nil {
					t.Fatal(err)
				}
				if expected := int32(sampling.Argmax(want)); token != expected {
					t.Fatalf("after slot reuse, row %d: got token %d, standalone %d", i, token, expected)
				}
			}
		})
	}
}

func TestBatchedQwen35ChunkedPrefillParity(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for name, fixture := range map[string]func(testing.TB) string{
		"dense": testutil.WriteQwen35GGUF,
		"moe":   testutil.WriteQwen35MoEGGUF,
	} {
		t.Run(name, func(t *testing.T) {
			testQwen35ChunkedPrefillParity(t, fixture)
		})
	}
}

func testQwen35ChunkedPrefillParity(t *testing.T, fixture func(testing.TB) string) {
	t.Helper()
	raw, err := gguf.OpenRawModel(fixture(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	const context, slots = 1536, 5
	arch := raw.Metadata["general.architecture"].(string)
	raw.Metadata[arch+".context_length"] = uint32(context)
	open := func() *batchedMetalDecoder {
		out, err := NewBatchedQuantMetalFromGGUF(raw, slots, context)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(out.Close)
		return out.(*batchedMetalDecoder)
	}
	batch, tokenwise := open(), open()
	lengths := []int{1, 7, 512, 513, 1500}
	seqs := make([]gpudecode.BatchSequence, slots)
	refs := make([]gpudecode.BatchSequence, slots)
	prompts := make([][]int32, slots)
	for i, length := range lengths {
		seqs[i], refs[i] = batch.NewSequence(), tokenwise.NewSequence()
		prompts[i] = make([]int32, length)
		for j := range length {
			prompts[i][j] = int32((13*i + 3*j + j/5) % testutil.Qwen35Fixture.Vocab)
		}
	}
	got, err := batch.Prefill(seqs, prompts)
	if err != nil {
		t.Fatal(err)
	}
	var active []gpudecode.BatchSequence
	var inputs []int32
	var lanes []int
	for pos := range lengths[len(lengths)-1] {
		active, inputs, lanes = active[:0], inputs[:0], lanes[:0]
		for i, prompt := range prompts {
			if pos < len(prompt) {
				active = append(active, refs[i])
				inputs = append(inputs, prompt[pos])
				lanes = append(lanes, i)
			}
		}
		next, err := tokenwise.Decode(active, inputs)
		if err != nil {
			t.Fatal(err)
		}
		for row, i := range lanes {
			if pos+1 == lengths[i] && (got[i] != next[row] || seqs[i].Len() != lengths[i]) {
				t.Fatalf("slot %d at length %d produced token %d and length %d, want token %d",
					i, lengths[i], got[i], seqs[i].Len(), next[row])
			}
		}
	}
	// A two-row append takes the overlapping convolution-window path.
	tails := [][]int32{{5, 6}, {2, 1}, {3, 5}, {6, 1}, {4, 7}}
	if _, err := batch.Prefill(seqs, tails); err != nil {
		t.Fatal(err)
	}
	inputs = inputs[:slots]
	for j := range 2 {
		for i := range tails {
			inputs[i] = tails[i][j]
		}
		if _, err := tokenwise.Decode(refs, inputs); err != nil {
			t.Fatal(err)
		}
	}
	q := batch.model.qwen35
	stateSize := q.valueHeads * 128 * 128
	windowSize := (q.taps - 1) * (2*q.keyHeads + q.valueHeads) * 128
	compare := func(label string, a, b buffer, stride int, tolerance float64) {
		t.Helper()
		x, y := make([]float32, stride*slots), make([]float32, stride*slots)
		if err := firstErr(a.DownloadF32(x), b.DownloadF32(y)); err != nil {
			t.Fatal(err)
		}
		var worst float64
		var at int
		for j := range x {
			// A long scan accumulates differences from the FP16 projection tiles.
			d := math.Abs(float64(x[j]-y[j])) / max(1, math.Abs(float64(y[j])))
			if math.IsNaN(d) {
				t.Fatalf("%s slot %d element %d has a non-finite difference", label, j/stride, j%stride)
			}
			if d > worst {
				worst, at = d, j
			}
		}
		if !(worst <= tolerance) {
			t.Errorf("%s slot %d element %d: chunked %g, tokenwise %g (normalized delta %g)", label, at/stride, at%stride, x[at], y[at], worst)
		}
	}
	for i, b := range batch.model.blocks {
		if b.dnet != nil {
			ref := tokenwise.model.blocks[i].dnet
			compare(fmt.Sprintf("layer %d recurrent state", i), b.dnet.state, ref.state, stateSize, 0.01)
			// A later MoE layer's raw convolution inputs include rounding
			// from both the preceding projections and the routed expert sum.
			compare(fmt.Sprintf("layer %d conv history", i), b.dnet.history[0], ref.history[0], windowSize, 0.012)
		}
	}
	for i := range inputs {
		inputs[i] = int32(i + 8)
	}
	after := func(dec gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence) []float32 {
		t.Helper()
		logits, err := dec.Logits(seqs, inputs)
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		data := make([]float32, logits.Rows()*logits.Cols())
		if err := logits.DownloadF32(data); err != nil {
			t.Fatal(err)
		}
		return data
	}
	x, y := after(batch, seqs), after(tokenwise, refs)
	for i := range x {
		if d := math.Abs(float64(x[i] - y[i])); !(d <= 0.01*max(1, math.Abs(float64(y[i])))) {
			t.Fatalf("post-prefill logit %d: chunked %g, tokenwise %g", i, x[i], y[i])
		}
	}
}

func TestBatchedQwen35LoneEncodeOverlap(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	open := func(async bool) *batchedMetalDecoder {
		t.Helper()
		dec, err := NewBatchedMetalFromGGUF(raw, 8, 24)
		if err != nil {
			t.Fatal(err)
		}
		b := dec.(*batchedMetalDecoder)
		b.model.ops.asyncEncode = async
		t.Cleanup(b.Close)
		return b
	}
	// Release the decoders before closing the mapped checkpoint.
	t.Cleanup(func() { _ = raw.Close() })
	candidate, baseline := open(true), open(false)
	actual := []gpudecode.BatchSequence{candidate.NewSequence(), candidate.NewSequence()}
	expected := []gpudecode.BatchSequence{baseline.NewSequence(), baseline.NewSequence()}
	for step, spec := range []struct {
		first, end int
		tokens     []int32
	}{
		{0, 1, []int32{7}}, {0, 1, []int32{8}},
		{1, 2, []int32{9}}, {0, 2, []int32{10, 11}},
		{0, 1, []int32{12}},
	} {
		got, err := candidate.Decode(actual[spec.first:spec.end], spec.tokens)
		if err != nil {
			t.Fatal(err)
		}
		want, err := baseline.Decode(expected[spec.first:spec.end], spec.tokens)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("step %d: asynchronous tokens %v, synchronous tokens %v", step, got, want)
		}
		if spec.end-spec.first == 1 {
			seq := actual[spec.first].(*metalBatchSequence)
			wantState := []uint32{candidate.cacheBase(seq), uint32(seq.Len())}
			if candidate.nextDecode == nil || !slices.Equal(candidate.nextStates, wantState) {
				t.Fatalf("step %d: missing next recorder for the active sequence", step)
			}
		} else if candidate.nextDecode != nil {
			t.Fatalf("step %d: wider decode retained the lone recorder", step)
		}
	}
	draft := []int{15, 16}
	got, err := candidate.verifyLookup(actual[0], draft)
	if err != nil {
		t.Fatal(err)
	}
	want, err := baseline.verifyLookup(expected[0], draft)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) || candidate.nextDecode != nil {
		t.Fatalf("lookahead kept a staged decode or changed verified tokens: got %v, want %v", got, want)
	}
	if _, err := candidate.Decode(actual[:1], []int32{17}); err != nil {
		t.Fatal(err)
	}
	actual[0].Release()
	if candidate.nextDecode != nil {
		t.Fatal("sequence release retained the next recorder")
	}
}

// A fresh prompt may start partway through a packed batch in a slot
// that still contains another request's state. The preceding slot must
// continue its own history while the new prompt starts from zero.
func TestQwen35PrefillReusedSlot(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const limit = 64
	raw := batchPrefixFixture(t, "qwen35", limit)
	run := func(reuse bool) []float32 {
		t.Helper()
		d, err := NewBatchedMetalFromGGUF(raw, 2, limit, WithMetalKVPoolTokens(2*limit))
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		b := d.(*batchedMetalDecoder)
		first, second := d.NewSequence(), d.NewSequence()
		defer first.Release()
		if err := cacheBatchPrompts(b, []gpudecode.BatchSequence{first}, [][]int32{{1, 7, 9}}); err != nil {
			t.Fatal(err)
		}
		if reuse {
			if err := cacheBatchPrompts(b, []gpudecode.BatchSequence{second}, [][]int32{{17, 4, 33, 2}}); err != nil {
				t.Fatal(err)
			}
			second.Release()
			second = d.NewSequence()
		}
		defer second.Release()
		active := []gpudecode.BatchSequence{first, second}
		if err := cacheBatchPrompts(b, active, [][]int32{{3, 5, 6}, {8, 11}}); err != nil {
			t.Fatal(err)
		}
		q := b.model.qwen35
		history := (q.taps - 1) * (2*q.keyHeads + q.valueHeads) * 128
		if b.prefillZero.n != history {
			t.Fatalf("zero scratch has %d floats, want %d for convolution history", b.prefillZero.n, history)
		}
		logits, err := d.Logits(active, []int32{4, 12})
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		out := make([]float32, logits.Rows()*logits.Cols())
		if err := logits.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	if !slices.Equal(run(false), run(true)) {
		t.Fatal("prior slot contents changed continuation logits")
	}
}

// A previously used decoder produced nonfinite scores on the 2B Q4_K_M
// checkpoint when the packed batch grew from 32 to 128 rows.
func TestQwen35PrefillBatchGrowth(t *testing.T) {
	run := qwen35GrowthProbe(t, 16, false)
	run(1, 32)
	run(4, 8)
	run(16, 2)
	run(16, 8)
}

// Reusing the decoder across these prompt and decode widths produced
// nonfinite Qwen3.5-9B logits at 48 and 56 slots on M2 Pro.
func TestQwen35DecodeBatchGrowth(t *testing.T) {
	run := qwen35GrowthProbe(t, 64, true)
	for _, slots := range []int{16, 32, 40, 48, 56, 64} {
		run(slots, 4)
	}
}

func qwen35GrowthProbe(t *testing.T, slots int, decode bool) func(int, int) {
	t.Helper()
	path := os.Getenv("GOAI_TEST_PAGED_QWEN_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_PAGED_QWEN_GGUF to a Qwen3.5 checkpoint")
	}
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	d, err := NewBatchedMetalFromGGUF(raw, slots, 512, WithMetalKVPoolTokens(8192))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	return func(n, rows int) {
		t.Helper()
		seqs := make([]gpudecode.BatchSequence, n)
		prompts := make([][]int32, n)
		input := make([]int32, n)
		for i := range seqs {
			seq := d.NewSequence()
			if seq == nil {
				t.Fatal("missing slot")
			}
			defer seq.Release()
			if decode {
				seqs[i] = seq
			} else {
				seqs[n-1-i] = seq
			}
			prompts[i] = make([]int32, rows)
			for j := range rows {
				prompts[i][j] = int32(1 + (j*13+i*11)%1024)
			}
			input[i] = int32(130 + i)
		}
		prefiller := d.(gpudecode.BatchedLlamaPrefiller)
		if err := cacheBatchPrompts(prefiller, seqs, prompts); err != nil {
			t.Fatal(err)
		}
		if decode {
			for range 20 {
				next, err := d.Decode(seqs, input)
				if err != nil {
					t.Fatal(err)
				}
				copy(input, next)
			}
		} else if err := cacheBatchPrompts(prefiller, seqs, prompts); err != nil {
			t.Fatal(err)
		}
		out, err := d.Logits(seqs, input)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Free()
		values := make([]float32, out.Rows()*out.Cols())
		if err := out.DownloadF32(values); err != nil {
			t.Fatal(err)
		}
		for i, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%d slots x %d rows: logit %d = %g", n, rows, i, v)
			}
		}
	}
}

func TestMetalBatchLogitsLifetime(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	batch, err := NewBatchedMetalFromGGUF(raw, 3, 24, WithMetalKVPoolTokens(128))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	seqs := []gpudecode.BatchSequence{batch.NewSequence(), batch.NewSequence(), batch.NewSequence()}
	logits := func(rows int) *metalBatchLogits {
		t.Helper()
		l, err := batch.Logits(seqs[:rows], []int32{1, 2, 3}[:rows])
		if err != nil {
			t.Fatal(err)
		}
		result := l.(*metalBatchLogits)
		t.Cleanup(result.Free)
		return result
	}
	read := func(l *metalBatchLogits) []float32 {
		t.Helper()
		v := make([]float32, l.Rows()*l.Cols())
		if err := l.DownloadF32(v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	first := logits(3)
	saved := read(first)
	second := logits(2)
	if first.buf == second.buf {
		t.Fatal("two live results share storage")
	}
	if _, err := batch.Decode(seqs[:1], []int32{4}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(saved, read(first)) {
		t.Fatal("subsequent decode overwrote live logits")
	}
	largest := first.buf
	first.Free()
	second.Free()
	again := logits(2)
	if again.buf != largest {
		t.Fatal("smaller result displaced larger scratch")
	}
	saved = read(again)
	for _, seq := range seqs {
		seq.Release()
	}
	batch.Close()
	if !slices.Equal(saved, read(again)) {
		t.Fatal("decoder close invalidated live logits")
	}
	again.Free()
}

// On M2 Pro, growing from a 40-row prefix to four 23-row appends after
// allocating a recurrent snapshot produced nonfinite first-layer outputs.
func TestQwen35BranchPrefillGrowth(t *testing.T) {
	path := os.Getenv("GOAI_TEST_PAGED_QWEN_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_PAGED_QWEN_GGUF to a Qwen3.5 checkpoint")
	}
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewBatchedMetalFromGGUF(raw, 16, 8192, WithMetalKVPoolTokens(8192))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	b := d.(*batchedMetalDecoder)
	fill := func(seqs []gpudecode.BatchSequence, rows [][]int32) {
		t.Helper()
		if err := b.prefillBatchCache(seqs, rows); err != nil {
			t.Fatal(err)
		}
	}
	warm := slices.Repeat([]int{111}, 15)
	first := b.NewSequenceForPrompt(warm[:12]).(*metalBatchSequence)
	fill([]gpudecode.BatchSequence{first}, [][]int32{slices.Repeat([]int32{111}, 11)})
	first.RememberPrompt(warm[:11])
	for range 4 {
		if _, err := b.Decode([]gpudecode.BatchSequence{first}, []int32{111}); err != nil {
			t.Fatal(err)
		}
	}
	first.RememberConsumed(warm)
	first.Release()

	ids := make([]int, 40)
	prefix := make([]int32, len(ids))
	for i := range ids {
		ids[i] = 2316 + i*17
		prefix[i] = int32(ids[i])
	}
	seqs := make([]gpudecode.BatchSequence, 4)
	suffixes := make([][]int32, len(seqs))
	last := make([]int32, len(seqs))
	var forks []promptPrefixFork
	for i := range seqs {
		last[i] = int32(3000 + i)
		suffixes[i] = slices.Repeat([]int32{last[i]}, 23)
		suffixes[i][0] = int32(2000 + i)
		seqs[i] = b.NewSequenceForPrompt(append(slices.Clone(ids), 2000+i))
		if i > 0 {
			forks = append(forks, promptPrefixFork{seqs[0], seqs[i], len(ids)})
		}
	}
	fill(seqs[:1], [][]int32{prefix})
	if err := b.forkPromptPrefixes(forks); err != nil {
		t.Fatal(err)
	}
	seqs[0].(*metalBatchSequence).rememberBlockPrefix(ids, branchCheckpoint)
	logits := func() []float32 {
		t.Helper()
		fill(seqs, suffixes)
		out, err := d.Logits(seqs, last)
		if err != nil {
			t.Fatal(err)
		}
		defer out.Free()
		values := make([]float32, out.Rows()*out.Cols())
		if err := out.DownloadF32(values); err != nil {
			t.Fatal(err)
		}
		return values
	}
	want := logits()
	for i, v := range want {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("nonfinite logit %d after shared prefill: %g", i, v)
		}
	}
	for _, seq := range seqs {
		seq.Release()
	}
	// The originals have gone away. Recreate all four branches from
	// the evictable checkpoint and compare the entire vocabulary.
	for i := range seqs {
		seqs[i] = b.NewSequenceForPrompt(append(slices.Clone(ids), 2000+i))
		defer seqs[i].Release()
		if seqs[i].Len() != len(ids) {
			t.Fatalf("restored %d rows, want %d", seqs[i].Len(), len(ids))
		}
	}
	if !slices.Equal(logits(), want) {
		t.Fatal("restoring the branch changed continuation logits")
	}
}
