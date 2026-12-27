//go:build darwin && cgo

package gpu

import (
	"io"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type qwen4Reference struct {
	m   *nlp.QuantQwen4
	ctx *backend.Context
	st  *nlp.Qwen4DecodeState
	row []float32
}

func openQwen4Fixture(t *testing.T) (*gguf.RawFileHandle, func() *qwen4Reference) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen4GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	m, err := nlp.QuantQwen4FromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return raw, func() *qwen4Reference {
		return &qwen4Reference{m: m, ctx: nlp.NewQuantProjectionContext(m.Out), st: m.NewDecodeState()}
	}
}

func (r *qwen4Reference) feed(t *testing.T, tokens ...int32) {
	t.Helper()
	for _, token := range tokens {
		logits, err := r.m.DecodeStep(r.ctx, r.st, int(token))
		if err != nil {
			t.Fatal(err)
		}
		r.row = append(r.row[:0], logits...)
	}
}

func openQwen4Batch(t *testing.T, raw *gguf.RawFileHandle, slots int, options ...MetalBatchOption) *batchedMetalDecoder {
	t.Helper()
	batch, err := NewBatchedMetalFromGGUF(raw, slots, testutil.Qwen4Fixture.Context, options...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(batch.Close)
	return batch.(*batchedMetalDecoder)
}

func qwen4Prompt(n, seed int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32((i*i*7 + 3*i + 5 + 11*seed) % 64)
	}
	return out
}

func compareQwen4(t *testing.T, batch *batchedMetalDecoder, seqs []gpudecode.BatchSequence, refs []*qwen4Reference, input []int32) {
	t.Helper()
	logits, err := batch.Logits(seqs, input)
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	got := make([]float32, logits.Rows()*logits.Cols())
	if err := logits.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, ref := range refs {
		ref.feed(t, input[i])
		for j, want := range ref.row {
			if g := got[i*len(ref.row)+j]; !(math.Abs(float64(g-want)) <= 0.02*max(1, math.Abs(float64(want)))) {
				t.Fatalf("row %d at length %d, logit %d: %g on Metal, %g on the CPU", i, seqs[i].Len(), j, g, want)
			}
		}
	}
}

// The prompts end before, at and after the point where attention starts to
// select blocks.
func TestQwen4MetalMatchesCPU(t *testing.T) {
	raw, reference := openQwen4Fixture(t)
	lengths := []int{1, 2, 14, 19, 20, 90}
	n := len(lengths)
	batch := openQwen4Batch(t, raw, n)
	seqs, refs, prompts, next := make([]gpudecode.BatchSequence, n), make([]*qwen4Reference, n), make([][]int32, n), make([]int32, n)
	for i, length := range lengths {
		seqs[i], refs[i], prompts[i] = batch.NewSequence(), reference(), qwen4Prompt(length, i)
		refs[i].feed(t, prompts[i]...)
		next[i] = int32(sampling.Argmax(refs[i].row))
	}
	got, err := batch.Prefill(seqs, prompts)
	if err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != next[i] {
			t.Errorf("prompt of %d tokens continues with %d, want %d", lengths[i], got[i], next[i])
		}
	}
	for step := range 8 {
		ordered, orderedRefs, input := make([]gpudecode.BatchSequence, n), make([]*qwen4Reference, n), make([]int32, n)
		for i := range n {
			slot := (i + step) % n
			ordered[i], orderedRefs[i], input[i] = seqs[slot], refs[slot], next[slot]
		}
		compareQwen4(t, batch, ordered, orderedRefs, input)
		for i := range n {
			next[i] = int32(sampling.Argmax(refs[i].row))
		}
	}
	// Append several tokens inside a block to an existing history.
	tail := qwen4Prompt(7, 3)
	tails := make([][]int32, n)
	for i := range tails {
		tails[i] = tail
		refs[i].feed(t, tail...)
	}
	if _, err := batch.Prefill(seqs, tails); err != nil {
		t.Fatal(err)
	}
	compareQwen4(t, batch, seqs, refs, qwen4Prompt(n, 5))

	// A reused slot must not see the old n-gram history.
	seqs[n-1].Release()
	seqs[n-1], refs[n-1] = batch.NewSequence(), reference()
	compareQwen4(t, batch, seqs[n-1:], refs[n-1:], []int32{9})
	compareQwen4(t, batch, seqs[n-1:], refs[n-1:], []int32{8})
}

// Checkpoints restore the recurrent layers together with the n-gram history,
// in the same slot, across page boundaries and for a second sequence.
func TestQwen4MetalPromptReuse(t *testing.T) {
	raw, reference := openQwen4Fixture(t)
	batch := openQwen4Batch(t, raw, 3)
	held := batch.NewSequence() // the reused slot is not the first
	defer held.Release()
	tokens := qwen4Prompt(80, 1)
	ids := make([]int, len(tokens))
	for i, id := range tokens {
		ids[i] = int(id)
	}
	start := 0
	for _, width := range []int{2, 2, 3, 27, 32, 2} {
		end := start + width
		seq := batch.NewSequenceForPrompt(ids[:end]).(*metalBatchSequence)
		if start != 0 && seq.Len() != min(start, end-1) {
			t.Fatalf("extension of %d tokens reused %d", start, seq.Len())
		}
		// Store a checkpoint before the last row.
		_, scores, err := batch.prefill([]gpudecode.BatchSequence{seq}, [][]int32{tokens[seq.Len():end]}, prefillScores, ids[:end-1])
		if err != nil {
			t.Fatal(err)
		}
		scores.Free()
		seq.RememberConsumed(ids[:end])
		seq.Release()

		replay := batch.NewSequenceForPrompt(ids[:end])
		if replay.Len() != end-1 {
			t.Fatalf("replay reused %d of %d tokens", replay.Len(), end)
		}
		seqs, refs := []gpudecode.BatchSequence{replay}, []*qwen4Reference{reference()}
		refs[0].feed(t, tokens[:end-1]...)
		compareQwen4(t, batch, seqs, refs, tokens[end-1:end])
		replay.(*metalBatchSequence).RememberConsumed(ids[:end])
		if peer := batch.NewSequenceForPrompt(ids[:end+1]); peer.Len() > 0 {
			ref := reference()
			ref.feed(t, tokens[:peer.Len()]...)
			seqs, refs = append(seqs, peer), append(refs, ref)
			for step := range 4 {
				compareQwen4(t, batch, seqs[1:], refs[1:], []int32{int32(3 + step)})
			}
			peer.Release()
		} else {
			t.Fatalf("no sequence reused the first %d tokens", end)
		}
		replay.Release()
		start = end
	}
}

// A chunk of a known prompt starts the reads for the next one, which must
// use them without reading again.
func TestQwen4MetalReadsAhead(t *testing.T) {
	raw, reference := openQwen4Fixture(t)
	batch := openQwen4Batch(t, raw, 2)
	held := batch.NewSequence()
	defer held.Release()
	tokens := qwen4Prompt(60, 1)
	ids := make([]int, len(tokens))
	for i, id := range tokens {
		ids[i] = int(id)
	}
	seqs, refs := []gpudecode.BatchSequence{batch.NewSequenceForPrompt(ids)}, []*qwen4Reference{reference()}
	q := batch.model.qwen35.qwen4
	for _, chunk := range [][2]int{{0, 20}, {20, 40}, {40, 59}} {
		if _, err := batch.Prefill(seqs, [][]int32{tokens[chunk[0]:chunk[1]]}); err != nil {
			t.Fatal(err)
		}
		end := min(2*chunk[1]-chunk[0], len(tokens))
		if q.ahead == nil {
			t.Fatalf("nothing was read after token %d", chunk[1])
		}
		<-q.ahead.done
		if history := tokens[chunk[1]-q.c.NGramSize+1 : chunk[1]]; !slices.Equal(q.ahead.tokens, tokens[chunk[1]:end]) || !slices.Equal(q.ahead.history, history) {
			t.Fatalf("after token %d: read %v behind %v, want %v behind %v", chunk[1], q.ahead.tokens, q.ahead.history, tokens[chunk[1]:end], history)
		}
	}
	refs[0].feed(t, tokens[:59]...)
	compareQwen4(t, batch, seqs, refs, tokens[59:])

	// Rows for other tokens or another history are not used.
	dst, want := make([]float32, 2*q.widths[qwen4Embed]), make([]float32, 2*q.widths[qwen4Embed])
	for _, next := range [][2]int32{{5, 1}, {6, 1}, {5, 2}} { // second token, history
		useAhead := next == [2]int32{5, 1}
		q.ahead = &qwen4ReadAhead{tokens: []int32{4, 5, 6}, history: []int32{1}, data: make([]float32, 3*q.widths[qwen4Embed]), rows: 9, done: make(chan struct{})}
		close(q.ahead.done)
		if _, err := q.model.ReadNGrams(want, []int32{4, next[0]}, next[1:]); err != nil {
			t.Fatal(err)
		}
		if _, err := q.readNGrams(dst, []int32{4, next[0]}, next[1:]); err != nil {
			t.Fatal(err)
		}
		if q.ahead != nil || slices.Equal(dst, want) == useAhead {
			t.Errorf("used the rows read ahead: %v, want %v", !slices.Equal(dst, want), useAhead)
		}
	}
}

// A rejected draft must not change the recurrent state, the n-gram history or
// the index, wherever it ends inside a block.
func TestQwen4MetalLookup(t *testing.T) {
	raw, reference := openQwen4Fixture(t)
	const n = 3
	batch := openQwen4Batch(t, raw, n)
	seqs, refs, oracles := make([]gpudecode.BatchSequence, n), make([]*qwen4Reference, n), make([]*qwen4Reference, n)
	prompts := make([][]int32, n)
	for i := range n {
		seqs[i], refs[i], oracles[i] = batch.NewSequence(), reference(), reference()
		prompts[i] = qwen4Prompt([]int{70, 9, 33}[i], []int{1, 2, 1}[i])
		refs[i].feed(t, prompts[i]...)
		oracles[i].feed(t, prompts[i]...)
	}
	if _, err := batch.Prefill(seqs, prompts); err != nil {
		t.Fatal(err)
	}
	for round := range 6 {
		windows, want := make([][]int, n), make([][]int, n)
		for i, o := range oracles {
			accept, reject := (round+i)%4, 1+(round+2*i)%6
			token := sampling.Argmax(o.row)
			windows[i] = append(windows[i], token)
			for range accept {
				o.feed(t, int32(token))
				token = sampling.Argmax(o.row)
				windows[i] = append(windows[i], token)
			}
			o.feed(t, int32(token))
			for j := range reject {
				windows[i] = append(windows[i], (sampling.Argmax(o.row)+1+j)%64)
			}
			want[i] = append(slices.Clone(windows[i][1:accept+1]), sampling.Argmax(o.row))
		}
		got, err := batch.verifyLookupBatch(seqs, windows)
		if err != nil {
			t.Fatal(err)
		}
		probe := make([]int32, n)
		for i := range n {
			if !slices.Equal(got[i], want[i]) {
				t.Fatalf("round %d, sequence %d accepted %v of %v, want %v", round, i, got[i], windows[i], want[i])
			}
			for _, id := range windows[i][:len(want[i])] {
				refs[i].feed(t, int32(id))
			}
			probe[i] = int32(sampling.Argmax(refs[i].row))
			oracles[i].feed(t, probe[i])
		}
		compareQwen4(t, batch, seqs, refs, probe)
	}
}

// Requests that join and leave at different times decode as on the CPU. The
// index stores binary16 keys, so prompts with nearly equal block scores (a
// relative difference below 1e-3) could select other blocks.
func TestQwen4MetalScheduler(t *testing.T) {
	raw, reference := openQwen4Fixture(t)
	dec, err := NewBatchedMetalFromGGUF(raw, 3, testutil.Qwen4Fixture.Context)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, PrefillChunk: 16})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	const n, maxNew = 6, 16
	want := make([][]int, n)
	prompts := make([][]int, n)
	for i := range n {
		tokens := qwen4Prompt([]int{70, 3, 33, 70, 9, 45}[i], 1+i%3)
		ref := reference()
		ref.feed(t, tokens...)
		for _, id := range tokens {
			prompts[i] = append(prompts[i], int(id))
		}
		for range maxNew {
			next := sampling.Argmax(ref.row)
			want[i] = append(want[i], next)
			ref.feed(t, int32(next))
		}
	}
	for round := range 2 {
		var wait sync.WaitGroup
		for i, prompt := range prompts {
			stream, err := s.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: maxNew})
			if err != nil {
				t.Fatal(err)
			}
			wait.Go(func() {
				var got []int
				for {
					id, err := stream.Next(t.Context())
					if err == io.EOF {
						break
					}
					if err != nil {
						t.Error(err)
						return
					}
					got = append(got, id)
				}
				if !slices.Equal(got, want[i]) {
					t.Errorf("round %d, request %d (%d cached): %v, want %v", round, i, stream.CachedPromptTokens(), got, want[i])
				}
			})
		}
		wait.Wait()
	}
	if reads := s.Metrics().NGramReads; reads.Rows == 0 || reads.Time <= 0 || reads.Wait <= 0 {
		t.Errorf("n-gram reads %+v", reads)
	}
}

func TestQwen4MetalMemory(t *testing.T) {
	raw, _ := openQwen4Fixture(t)
	memory, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	table := int64(len(raw.Tensors[qwen4NGramTable].Data))
	var all int64
	for _, tensor := range raw.Tensors {
		all += int64(len(tensor.Data))
	}
	c := testutil.Qwen4Fixture
	if memory.DiskWeights != table || memory.Weights != all-table || !memory.Batchable || memory.SupportsQ8KV || memory.SupportsPagedQ8KV {
		t.Errorf("memory %+v, n-gram table of %d bytes", memory, table)
	}
	// One of four layers attends.
	if got, want := memory.KVBytes(false), int64(2*(2*c.KVHeads*c.HeadDim+c.IndexDim)); got != want {
		t.Errorf("%d KV bytes per token, want %d", got, want)
	}
	batch := openQwen4Batch(t, raw, 1)
	if got, want := batch.paged.layout.pageBytes, memory.KVBytes(false)*metalKVPageTokens; got != want {
		t.Errorf("a page has %d bytes, want %d", got, want)
	}
	if got := batch.model.promptSnapshotBytes(); got > memory.StatePerStream {
		t.Errorf("a checkpoint of %d bytes exceeds the state of %d bytes", got, memory.StatePerStream)
	}
}

func TestQwen4MetalRefusesUnsupportedOptions(t *testing.T) {
	raw, _ := openQwen4Fixture(t)
	for name, option := range map[string]MetalBatchOption{
		"Q8 KV":          WithMetalKVQ8(),
		"control vector": WithMetalControlVector([][]float32{make([]float32, testutil.Qwen4Fixture.Dim)}),
		"CPU experts":    WithMetalCPUExperts([]int{0}),
		"CPU FFN":        WithMetalCPUFFN([]int{0}),
		"disk cache":     WithMetalKVDiskCache(t.TempDir(), 1<<20, 32),
		"expert slots":   WithMetalExpertStream(8),
	} {
		if batch, err := NewBatchedMetalFromGGUF(raw, 1, 64, option); err == nil {
			batch.Close()
			t.Errorf("%s: accepted", name)
		}
	}
}
