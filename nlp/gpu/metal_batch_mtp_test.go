//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
)

// Keep drafting enabled for the state-parity test even on a busy GPU.
// Execute the real paired ordinary step, but give the cost gate a fixed
// reference duration. Adaptive fallback is exercised in batch_mtp_test.
type mtpStateParityDecoder struct{ *batchedMetalDecoder }

func (d mtpStateParityDecoder) decodeBesideMTP(seqs []gpudecode.BatchSequence, tokens []int32) ([]int32, time.Duration, error) {
	next, _, err := d.batchedMetalDecoder.decodeBesideMTP(seqs, tokens)
	return next, time.Hour, err
}

func TestBatchedQwen35MetalMTPMaintainsDraftAndPromptState(t *testing.T) {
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
			const slots = 3
			dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, 32)
			if err != nil {
				t.Fatal(err)
			}
			scheduler, err := NewBatchScheduler(mtpStateParityDecoder{dec.(*batchedMetalDecoder)}, BatchSchedulerConfig{
				ReusePrompt: true, Speculative: SpeculativeMTP, PrefillChunk: 2, TokenBudget: 6,
			})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			defer scheduler.Close()

			prompts := [][]int{{3, 17, 42, 5, 63, 0, 29}, {11, 12, 4, 22, 6}, {18}}
			ctx := context.Background()
			run := func(disable bool, warm bool) [][]int {
				t.Helper()
				streams := make([]*BatchStream, slots)
				for i, prompt := range prompts {
					streams[i], err = scheduler.Submit(ctx, BatchRequest{
						Prompt: prompt, MaxNew: 7, DisableSpeculation: disable,
					})
					if err != nil {
						t.Fatal(err)
					}
				}
				out := make([][]int, slots)
				for i, stream := range streams {
					for {
						token, err := stream.Next(ctx)
						if err == io.EOF {
							break
						}
						if err != nil {
							t.Fatal(err)
						}
						out[i] = append(out[i], token)
					}
					stats := stream.SpeculationStats()
					if disable && stats.Proposed != 0 || !disable && stats.Proposed < 2 {
						t.Errorf("slot %d MTP disabled=%t: stats %+v", i, disable, stats)
					}
					if warm && stream.CachedPromptTokens() != len(prompts[i])-1 {
						t.Errorf("slot %d reused %d tokens, want %d", i, stream.CachedPromptTokens(), len(prompts[i])-1)
					}
				}
				return out
			}
			ordinary := run(true, false)
			for i, got := range [][][]int{run(false, false), run(false, true)} {
				for slot := range got {
					if !slices.Equal(got[slot], ordinary[slot]) {
						t.Fatalf("MTP run %d slot %d: got %v, ordinary %v", i, slot, got[slot], ordinary[slot])
					}
				}
			}
		})
	}
}

func TestBatchedQwen35MetalMTPDraftsForSeveralSlots(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if err := testutil.AppendQwen35Draft(raw.RawFile, testutil.Qwen35Fixture.Layers, testutil.Qwen35Fixture.Dim); err != nil {
		t.Fatal(err)
	}
	model, err := NewBatchedQuantMetalFromGGUF(raw, 3, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	b := model.(*batchedMetalDecoder)
	if err := b.enableMTP(); err != nil {
		t.Fatal(err)
	}
	active := []gpudecode.BatchSequence{
		b.newSequenceForMTP(nil), b.newSequenceForMTP(nil), b.NewSequence(),
	}
	prompts := [][]int32{{5, 6, 8}, {4, 17, 1, 24}, {11, 16, 5}}
	if _, err := b.Prefill(active, prompts); err != nil {
		t.Fatal(err)
	}
	out, proposed, err := b.verifyMTP(active, []int32{20, 9, 18}, []bool{true, true, false})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(proposed, []bool{true, true, false}) {
		t.Fatalf("grouped proposals: got %v", proposed)
	}
	for i, seq := range active {
		if got, want := seq.Len(), len(prompts[i])+len(out[i]); got != want {
			t.Fatalf("slot %d: committed %d tokens, want %d", i, got, want)
		}
	}
}

func TestBatchedQwen35MetalMTPRequiresDraftHead(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativeMTP})
	if err == nil {
		scheduler.Close()
		t.Fatal("enabled MTP on a checkpoint without a draft head")
	}
	dec.Close()
}

func testMTPPrefixModels(t *testing.T, run func(*testing.T, *batchedMetalDecoder)) {
	t.Helper()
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
			model, err := NewBatchedQuantMetalFromGGUF(raw, 2, 2*sharedPromptBlock)
			if err != nil {
				t.Fatal(err)
			}
			defer model.Close()
			b := model.(*batchedMetalDecoder)
			if err := b.enableMTP(); err != nil {
				t.Fatal(err)
			}
			run(t, b)
		})
	}
}

func TestBatchedQwen35MetalMTPBranchScores(t *testing.T) {
	testMTPPrefixModels(t, func(t *testing.T, b *batchedMetalDecoder) {
		// Keep slot zero occupied. Both carry rows must come from slot one.
		defer b.NewSequence().Release()
		prefill := func(s *metalBatchSequence, ids ...int32) {
			t.Helper()
			if _, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{ids}); err != nil {
				t.Fatal(err)
			}
		}
		read := func(logits buffer, n int) []float32 {
			t.Helper()
			values := make([]float32, n)
			if err := logits.DownloadF32(values); err != nil {
				t.Fatal(err)
			}
			return values
		}
		scores := func(s *metalBatchSequence) []float32 {
			t.Helper()
			prefill(s, 12, 4)
			target := read(b.model.logits.b, b.model.v)
			d := b.mtp.draft
			var batch metalLookupBatch
			batch.append(s, []int{9}, uint32(s.slot*d.maxLen*d.kvDim))
			if _, err := b.mtp.predict(&batch); err != nil {
				t.Fatal(err)
			}
			return append(target, read(d.logits.b, d.v)...)
		}
		const boundary = sharedPromptBlock
		prefix := make([]int, boundary, boundary)
		rows := make([]int32, boundary)
		for i := range prefix {
			prefix[i] = (7*i + 3) % 23
			rows[i] = int32(prefix[i])
		}
		suffix := func(ids ...int) []int { return append(slices.Clone(prefix), ids...) }
		first := b.newSequenceForMTP(nil).(*metalBatchSequence)
		prefill(first, rows...)
		carry := func() []float32 { return read(b.mtp.tail, 4*b.model.d)[2*b.model.d:] }
		expectedCarry := carry()
		step := batchIteration{checkpointSpacing: boundary, groups: [][]int32{rows}, prefill: []*scheduledBatchRequest{{seq: first, history: suffix(19, 8, 10), mtp: true, reusePrompt: true}}}
		step.advancePrefill(0)
		prefill(first, 19, 8)
		first.RememberPrompt(suffix(19, 8))
		prefill(first, 10)
		first.RememberConsumed(suffix(19, 8, 10))
		first.Release()
		branch := b.newSequenceForMTP(suffix(12, 4, 9)).(*metalBatchSequence)
		if branch.Len() != boundary || branch.mtp.position != boundary {
			t.Fatalf("unpaired branch at target %d, draft %d", branch.Len(), branch.mtp.position)
		}
		if !slices.Equal(carry(), expectedCarry) {
			t.Fatal("restored draft carry differs from saved boundary")
		}
		got := scores(branch)
		branch.Release()
		cold := b.newSequenceForMTP(nil).(*metalBatchSequence)
		prefill(cold, rows...)
		if want := scores(cold); !slices.Equal(got, want) {
			t.Fatal("restored target or draft logits differ from cold prefill")
		}
		cold.Release()
		plain := b.NewSequenceForPrompt(prefix).(*metalBatchSequence)
		prefill(plain, rows...)
		plain.rememberBlockPrefix(prefix, periodicCheckpoint)
		prefill(plain, 19)
		plain.RememberConsumed(suffix(19))
		plain.Release()
		miss := b.newSequenceForMTP(suffix(12)).(*metalBatchSequence)
		if miss.Len() != 0 {
			t.Fatalf("reused %d target-only rows for MTP", miss.Len())
		}
		miss.Release()
	})
}

// Overwrite the follower's draft KV, including the first uncommitted row.
// The fork must copy the committed rows and stop before that sentinel.
func checkMTPForkKV(t *testing.T, d *Decoder, src, dst, rows int) func() {
	t.Helper()
	rowBytes := int(d.kvStorage.bytesFor(int64(d.kvDim)))
	stride := d.maxLen * rowBytes
	committed := rows * rowBytes
	want := make([][]byte, 2)
	buffers := []buffer{d.blocks[0].kC, d.blocks[0].vC}
	for i, kv := range buffers {
		data := make([]byte, committed+rowBytes)
		if err := kv.(byteRangeBuffer).DownloadBytesRange(src*stride, data); err != nil {
			t.Fatal(err)
		}
		other := slices.Clone(data)
		for j := range other {
			other[j] = ^other[j]
		}
		if err := kv.(byteRangeBuffer).UploadBytesRange(dst*stride, other); err != nil {
			t.Fatal(err)
		}
		copy(data[committed:], other[committed:])
		want[i] = data
	}
	return func() {
		t.Helper()
		for i, kv := range buffers {
			got := make([]byte, len(want[i]))
			if err := kv.(byteRangeBuffer).DownloadBytesRange(dst*stride, got); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, want[i]) {
				t.Fatalf("draft KV buffer %d differs across fork boundary %d", i, rows)
			}
		}
	}
}

func TestBatchedQwen35MetalMTPLiveFork(t *testing.T) {
	testMTPPrefixModels(t, func(t *testing.T, b *batchedMetalDecoder) {
		prefill := func(s *metalBatchSequence, ids ...int32) {
			t.Helper()
			if _, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{ids}); err != nil {
				t.Fatal(err)
			}
		}
		scores := func(s *metalBatchSequence) []float32 {
			t.Helper()
			var batch metalLookupBatch
			window := []int{6}
			if s.mtp.position < s.length {
				window = []int{s.mtp.lagToken, 6}
			}
			d := b.mtp.draft
			batch.append(&metalBatchSequence{slot: s.slot, length: s.mtp.position}, window, uint32(s.slot*d.maxLen*d.kvDim))
			if _, err := b.mtp.predict(&batch); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, d.v+b.model.v)
			if err := d.logits.b.DownloadF32(out[:d.v]); err != nil {
				t.Fatal(err)
			}
			prefill(s, 6, 12, 8)
			if err := b.model.logits.b.DownloadF32(out[d.v:]); err != nil {
				t.Fatal(err)
			}
			return out
		}
		for lag := 0; lag <= 1; lag++ {
			source := b.newSequenceForMTP(nil).(*metalBatchSequence)
			target := b.newSequenceForMTP(nil).(*metalBatchSequence)
			seed := func(s *metalBatchSequence) {
				prefill(s, 7, 3, 5, 11, 2, 17)
				if lag == 1 {
					s.mtp.position--
					s.mtp.lagToken = 17
				}
			}
			seed(target)
			want := scores(target)
			target.Release()
			target = b.newSequenceForMTP(nil).(*metalBatchSequence)
			prefill(target, 9, 13)
			seed(source)
			// Some fixture embeddings give identical carries for different
			// prompts. Seed the destination so omitting either row is visible.
			width := 2 * b.model.d
			carry := make([]float32, 2*width)
			if err := b.mtp.tail.DownloadF32(carry); err != nil {
				t.Fatal(err)
			}
			from := carry[source.slot*width:][:width]
			to := carry[target.slot*width:][:width]
			for i := range to {
				to[i] = from[i] + 10
			}
			if err := b.mtp.tail.UploadF32(carry); err != nil {
				t.Fatal(err)
			}
			checkKV := checkMTPForkKV(t, b.mtp.draft, source.slot, target.slot, source.mtp.position)
			if err := b.forkPromptPrefixes([]promptPrefixFork{{source, target, source.Len()}}); err != nil {
				t.Fatal(err)
			}
			checkKV()
			if source.Len() != target.Len() || *source.mtp != *target.mtp || source.mtp == target.mtp {
				t.Fatalf("lag %d: inconsistent fork metadata", lag)
			}
			if err := b.mtp.tail.DownloadF32(carry); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(from, to) {
				t.Fatalf("lag %d: incomplete draft carry", lag)
			}
			if got := scores(target); !slices.Equal(got, want) {
				t.Fatalf("lag %d: forked draft or target scores differ from cold slot", lag)
			}
			if got := scores(source); !slices.Equal(got, want) {
				t.Fatalf("lag %d: fork changed the leader", lag)
			}
			source.Release()
			target.Release()
		}
	})
}

// Ordinary steps between drafts leave target and draft where a prompt with the
// same tokens would, for every slot of the batch.
func TestBatchedQwen35MetalMTPKeepsDraftBesidePlainSteps(t *testing.T) {
	testMTPPrefixModels(t, func(t *testing.T, b *batchedMetalDecoder) {
		prefill := func(s *metalBatchSequence, ids ...int32) {
			t.Helper()
			if _, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{ids}); err != nil {
				t.Fatal(err)
			}
		}
		// scores returns the next draft vocabulary, then the target's.
		scores := func(s *metalBatchSequence) []float32 {
			t.Helper()
			d := b.mtp.draft
			if s.mtp == nil || s.mtp.position != s.length {
				t.Fatalf("slot %d: the draft does not follow the target", s.slot)
			}
			var batch metalLookupBatch
			batch.append(s, []int{6}, uint32(s.slot*d.maxLen*d.kvDim))
			if _, err := b.mtp.predict(&batch); err != nil {
				t.Fatal(err)
			}
			out := make([]float32, d.v+b.model.v)
			if err := d.logits.b.DownloadF32(out[:d.v]); err != nil {
				t.Fatal(err)
			}
			prefill(s, 6)
			if err := b.model.logits.b.DownloadF32(out[d.v:]); err != nil {
				t.Fatal(err)
			}
			return out
		}
		prompts := [2][]int32{{7, 3, 5, 11, 2, 17}, {4, 19, 8}}
		steps := [][]int32{{9, 14}, {21, 1}}
		var want [2][]float32
		for i, prompt := range prompts {
			cold := b.newSequenceForMTP(nil).(*metalBatchSequence)
			prefill(cold, append(slices.Clone(prompt), steps[0][i], steps[1][i])...)
			want[i] = scores(cold)
			cold.Release()
		}
		for lag := range 2 {
			var seqs [2]*metalBatchSequence
			active := make([]gpudecode.BatchSequence, 2)
			for i, prompt := range prompts {
				seqs[i] = b.newSequenceForMTP(nil).(*metalBatchSequence)
				active[i] = seqs[i]
				prefill(seqs[i], prompt...)
				if lag == 1 {
					// An accepted draft leaves its last token to the next cycle.
					seqs[i].mtp.position--
					seqs[i].mtp.lagToken = int(prompt[len(prompt)-1])
				}
			}
			for _, tokens := range steps {
				if _, elapsed, err := b.decodeBesideMTP(active, tokens); err != nil || elapsed <= 0 {
					t.Fatalf("ordinary step took %v: %v", elapsed, err)
				}
			}
			for i, s := range seqs {
				got := scores(s)
				for j, v := range got {
					if math.Abs(float64(v-want[i][j])) > 1e-3 {
						t.Fatalf("lag %d slot %d: score %d is %v, cold prompt has %v", lag, i, j, v, want[i][j])
					}
				}
				s.Release()
			}
		}
	})
}

// Suspending the drafts lets the ordinary decoder stage its next step again.
func TestBatchedQwen35MetalMTPPauseRestoresStaging(t *testing.T) {
	testMTPPrefixModels(t, func(t *testing.T, b *batchedMetalDecoder) {
		if !b.model.ops.asyncEncode {
			t.Skip("the decoder does not stage steps")
		}
		s := b.newSequenceForMTP(nil).(*metalBatchSequence)
		defer s.Release()
		active := []gpudecode.BatchSequence{s}
		if _, err := b.Prefill(active, [][]int32{{7, 3, 5}}); err != nil {
			t.Fatal(err)
		}
		s.suspendMTP()
		if _, err := b.Decode(active, []int32{9}); err != nil {
			t.Fatal(err)
		}
		if b.nextDecode == nil {
			t.Fatal("a paused decoder does not stage its next step")
		}
	})
}

// The draft follows its own rows of a captured batch. The fixture gives equal
// residuals to different tokens, so the rows are marked by hand.
func TestBatchedQwen35MetalMTPReadsItsCapturedRows(t *testing.T) {
	testMTPPrefixModels(t, func(t *testing.T, b *batchedMetalDecoder) {
		s := b.newSequenceForMTP(nil).(*metalBatchSequence)
		defer s.Release()
		if _, err := b.Prefill([]gpudecode.BatchSequence{s}, [][]int32{{7, 3, 5}}); err != nil {
			t.Fatal(err)
		}
		width := b.model.d
		captured, err := b.model.ops.scratchBuffer(4 * width)
		if err != nil {
			t.Fatal(err)
		}
		defer captured.Release()
		rows := make([]float32, 4*width)
		for i := range rows {
			rows[i] = float32(1 + i/width)
		}
		if err := captured.UploadF32(rows); err != nil {
			t.Fatal(err)
		}
		if err := b.mtp.prefill(s, []int{9, 14}, s.length, captured, 1); err != nil {
			t.Fatal(err)
		}
		tail, inputs := make([]float32, 4*width), make([]float32, 2*width)
		if err := firstErr(b.mtp.tail.DownloadF32(tail), b.mtp.inputs.b.DownloadF32(inputs)); err != nil {
			t.Fatal(err)
		}
		tail = tail[2*width*s.slot:]
		if tail[0] != 2 || tail[width] != 3 || inputs[width] != 2 {
			t.Fatalf("carry rows %v and %v, second input %v; want 2, 3 and 2", tail[0], tail[width], inputs[width])
		}
	})
}
