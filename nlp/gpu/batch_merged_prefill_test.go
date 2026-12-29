package gpu

import (
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// mergeProbe records the prompt chunks a real decoder would run.
type mergeProbe struct {
	gpudecode.BatchedLlamaPrefiller
	refuse bool
	chunks []int
	passes int
}

func (p *mergeProbe) mixedPromptRows(_, limit, _ int) int { return limit }
func (p *mergeProbe) canMix(int, int) bool                { return false }
func (p *mergeProbe) mixedStep([]gpudecode.BatchSequence, [][]int32, int, bool) ([]int32, gpudecode.BatchLogits, error) {
	panic("mixed step for a lone prompt")
}

func (p *mergeProbe) canMergeExperts(gpudecode.BatchSequence, int) bool { return !p.refuse }

func (p *mergeProbe) canMergeExpertTail(_, _, rows int) bool { return rows >= groupedExpertRows }

func (p *mergeProbe) prefillMergedExperts(_ gpudecode.BatchSequence, prompt []int32, chunk int, _ []int) error {
	p.passes++
	for at := 0; at < len(prompt); at += chunk {
		p.chunks = append(p.chunks, min(chunk, len(prompt)-at))
	}
	return nil
}

func (p *mergeProbe) prefillBatchCache(_ []gpudecode.BatchSequence, prompts [][]int32) error {
	p.passes++
	for _, prompt := range prompts {
		p.chunks = append(p.chunks, len(prompt))
	}
	return nil
}

type savedStop struct {
	length int
	kind   checkpointKind
}

type mergeSequence struct{ saved []savedStop }

func (*mergeSequence) Len() int { return 0 }
func (*mergeSequence) Release() {}
func (s *mergeSequence) rememberBlockPrefix(tokens []int, kind checkpointKind) {
	s.saved = append(s.saved, savedStop{len(tokens), kind})
}

// A merged pass must run the same chunks and save the same states as the
// separate passes it replaces.
func TestMergedPrefillKeepsChunksAndCheckpoints(t *testing.T) {
	const chunk, context = 64, 4096
	run := func(step batchIteration, r scheduledBatchRequest, merge int) ([]int, []savedStop, int) {
		probe, seq := new(mergeProbe), new(mergeSequence)
		step.mixed, step.mergeRows, r.seq = probe, merge, seq
		r.stream = &BatchStream{tokens: make(chan BatchToken, 1)}
		for r.pos < len(r.history)-1 {
			step.build([]*scheduledBatchRequest{&r}, chunk, chunk, 8, true, false, context)
			if err := step.execute(nil, probe, true, SpeculativeOff); err != nil {
				t.Fatal(err)
			}
		}
		return probe.chunks, seq.saved, probe.passes
	}
	merged := 0
	for _, spacing := range []int{0, 32, 64, 96, 128, 256} {
		for _, slots := range []int{0, 1, 2, 4} {
			for _, limit := range []int{-1, 0, 2, 5} {
				for _, tokens := range []int{65, 129, 130, 257, 300, 513, 1024, 1500} {
					for _, branch := range [][2]int{{0, 0}, {192, 0}, {0, 100}, {256, 320}} {
						step := batchIteration{checkpointSpacing: spacing, checkpointSlots: slots, checkpointLimit: limit}
						r := scheduledBatchRequest{history: make([]int, tokens), promptLen: tokens, end: tokens,
							reusePrompt: true, sharedPrefix: min(branch[0], tokens-1), queuedPrefix: min(branch[1], tokens-1)}
						wantChunks, wantSaved, passes := run(step, r, 0)
						chunks, saved, fewer := run(step, r, 4*chunk)
						if !slices.Equal(chunks, wantChunks) || !slices.Equal(saved, wantSaved) {
							t.Fatalf("spacing %d slots %d limit %d tokens %d branch %v:\nchunks %v saved %v\nwant   %v saved %v",
								spacing, slots, limit, tokens, branch, chunks, saved, wantChunks, wantSaved)
						}
						if fewer < passes {
							merged++
						}
					}
				}
			}
		}
	}
	if merged < 100 {
		t.Fatalf("only %d cases merged any chunks", merged)
	}
}

func TestMergedPrefillNeedsLonePrompt(t *testing.T) {
	const chunk, context = 64, 4096
	prompt := func() *scheduledBatchRequest {
		return &scheduledBatchRequest{history: make([]int, 1000), promptLen: 1000, end: 1001, seq: new(mergeSequence),
			stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	}
	build := func(probe *mergeProbe, merge int, running ...*scheduledBatchRequest) int {
		step := batchIteration{mixed: probe, mergeRows: merge}
		step.build(running, 128, chunk, 8, true, false, context)
		return step.mergeChunk
	}
	if got := build(new(mergeProbe), 256, prompt()); got != chunk {
		t.Fatalf("a lone prompt merged chunks of %d", got)
	}
	for _, tc := range []struct {
		quiet time.Duration
		want  int
	}{{mergeQuietTime / 2, 0}, {2 * mergeQuietTime, chunk}} {
		step := batchIteration{mixed: new(mergeProbe), mergeRows: 256}
		step.build([]*scheduledBatchRequest{prompt(), prompt()}, 128, chunk, 8, true, false, context)
		if step.lastShared.IsZero() {
			t.Fatal("two prompts did not count as shared use")
		}
		step.lastShared = step.lastShared.Add(-tc.quiet)
		step.build([]*scheduledBatchRequest{prompt()}, 128, chunk, 8, true, false, context)
		if step.mergeChunk != tc.want {
			t.Errorf("%v after shared use: merged chunks of %d, want %d", tc.quiet, step.mergeChunk, tc.want)
		}
	}
	decoding := prompt()
	decoding.pos = 999
	mtp := prompt()
	mtp.mtp = true
	for name, got := range map[string]int{
		"disabled":       build(new(mergeProbe), 0, prompt()),
		"single chunk":   build(new(mergeProbe), 2*chunk-1, prompt()),
		"second prompt":  build(new(mergeProbe), 256, prompt(), prompt()),
		"active decode":  build(new(mergeProbe), 256, prompt(), decoding),
		"MTP":            build(new(mergeProbe), 256, mtp),
		"other decoders": build(&mergeProbe{refuse: true}, 256, prompt()),
	} {
		if got != 0 {
			t.Errorf("%s: merged chunks of %d", name, got)
		}
	}
}

func TestMergedPrefillTail(t *testing.T) {
	const chunk = 512
	for _, tc := range []struct {
		tokens, limit, checkpoint, want int
	}{
		{544, 2048, 0, 512}, // 31 remaining cache rows
		{545, 2048, 0, 544},
		{1024, 2048, 0, 1023},
		{1281, 2048, 0, 1280},
		{1281, 1024, 0, 1024},
		{1281, 2048, 512, 512},
		{1281, 2048, 1024, 1024},
		{1281, 2048, 1200, 1024}, // a partial checkpoint is not the final chunk
	} {
		probe := new(mergeProbe)
		step := batchIteration{mixed: probe, mergeRows: tc.limit, checkpointSpacing: 512, checkpointLimit: -1}
		r := scheduledBatchRequest{seq: new(mergeSequence), history: make([]int, tc.tokens), promptLen: tc.tokens, end: tc.tokens + 1,
			reusePrompt: tc.checkpoint > 0, queuedPrefix: tc.checkpoint}
		if got := step.mergedRows(&r, chunk, 4096); got != tc.want {
			t.Errorf("tokens=%d limit=%d checkpoint=%d: merged %d, want %d", tc.tokens, tc.limit, tc.checkpoint, got, tc.want)
		}
	}
}

func TestMergedPrefillCalibratedCheckpoints(t *testing.T) {
	const chunk = 256
	for _, tc := range []struct {
		pos, end, want int
	}{
		{0, 287, 256},   // tail too short
		{0, 288, 288},   // first eligible tail
		{0, 507, 507},   // before the first checkpoint
		{0, 640, 512},   // retain the periodic checkpoint
		{512, 832, 320}, // merge after a saved checkpoint
		{512, 833, 256}, // the final page boundary is inside the tail
	} {
		step := batchIteration{mixed: new(mergeProbe), mergeRows: 2048, checkpointSpacing: 512, checkpointLimit: 32}
		r := scheduledBatchRequest{seq: new(mergeSequence), pos: tc.pos, history: make([]int, tc.end+1), reusePrompt: true}
		if got := step.mergedRows(&r, chunk, 4096); got != tc.want {
			t.Errorf("cache rows [%d,%d): merged %d, want %d", tc.pos, tc.end, got, tc.want)
		}
	}
}

type tailBank struct {
	gpudecode.Weight
	grouped bool
}

func (b tailBank) GroupsMLX4Prompt(int) bool { return b.grouped }

func TestMLX4MergeTailEligibility(t *testing.T) {
	d := Decoder{qwen35: &qwen35Decoder{mlx4Experts: true}, blocks: []block{{moeBank: tailBank{grouped: true}}}}
	for _, tc := range []struct {
		full, chunk, tail int
		want              bool
	}{
		{512, 512, 31, false}, {512, 512, 32, true}, {512, 512, 511, true}, {512, 512, 512, false},
		{128, 128, 64, false}, {256, 256, 31, false}, {256, 256, 32, true}, {256, 256, 255, true},
		{256, 256, 256, false}, {1024, 256, 255, true}, {1280, 256, 32, false},
		{1024, 512, 256, true}, {1024, 512, 257, false}, {1536, 512, 128, false},
	} {
		if got := d.mergeMLX4Tail(tc.full, tc.chunk, tc.tail); got != tc.want {
			t.Errorf("%+v: got %v", tc, got)
		}
	}
	d.blocks[0].moeBank = tailBank{}
	if d.mergeMLX4Tail(512, 512, 64) {
		t.Fatal("merged without grouped kernel support")
	}
	d.blocks[0].moeBank = tailBank{grouped: true}
	d.qwen35.mlx4Experts = false
	if d.mergeMLX4Tail(512, 512, 64) {
		t.Fatal("merged without MLX4 experts")
	}
}

func TestShortSharedCheckpoint(t *testing.T) {
	const chunk = 256
	for _, tc := range []struct {
		name                 string
		shared, slots, limit int
		reuse, want          bool
	}{
		{"inside", 300, 2, 0, true, true},
		{"exact", 256, 2, 2, true, true},
		{"short", 255, 2, 0, true, false},
		{"periodic", 512, 2, 0, true, false},
		{"disabled", 300, 2, -1, true, false},
		{"last-only", 300, 2, 1, true, false},
		{"tight", 300, 1, 0, true, false},
		{"private", 300, 2, 0, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			probe, seq := new(mergeProbe), new(mergeSequence)
			step := batchIteration{mixed: probe, mergeRows: 1024, checkpointSpacing: 512, checkpointSlots: tc.slots, checkpointLimit: tc.limit}
			r := &scheduledBatchRequest{history: make([]int, 513), promptLen: 513, end: 514, seq: seq,
				stream: &BatchStream{tokens: make(chan BatchToken, 1)}, reusePrompt: tc.reuse, sharedPrefix: tc.shared}
			for r.pos < 512 {
				step.build([]*scheduledBatchRequest{r}, 512, chunk, 32, true, false, 2048)
				if err := step.execute(nil, probe, true, SpeculativeOff); err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(probe.chunks, []int{chunk, chunk}) {
				t.Fatalf("chunks %v", probe.chunks)
			}
			var want []savedStop
			if tc.want {
				want = []savedStop{{chunk, sharedCheckpoint}}
			}
			if !slices.Equal(seq.saved, want) || probe.passes != 1+len(want) {
				t.Fatalf("saved %v in %d passes, want %v", seq.saved, probe.passes, want)
			}
		})
	}
}

func TestMLX4SharedScanEligibility(t *testing.T) {
	d := &batchedMetalDecoder{paged: &metalPagedKV{}, model: &Decoder{
		qwen35: &qwen35Decoder{mlx4Experts: true, prefillRows: 512},
		blocks: []block{{moeBank: tailBank{grouped: true}}}, topK: 8, nExperts: 256,
	}}
	r := &scheduledBatchRequest{seq: &metalBatchSequence{decoder: d}, reusePrompt: true, history: make([]int, 513)}
	b := batchIteration{mixed: d, checkpointSpacing: 512, checkpointSlots: 2, prefill: []*scheduledBatchRequest{r}}
	for _, tc := range []struct{ header, rows, want int }{
		{255, 300, 0}, {256, 256, 0}, {256, 257, 256}, {330, 345, 320}, {511, 512, 480}, {512, 512, 0}, {330, 513, 0},
	} {
		r.sharedPrefix = tc.header
		dec, got := b.scanHeader(true, tc.rows)
		if len(got) != tc.want || (dec != nil) != (tc.want > 0) {
			t.Errorf("%+v: got %d", tc, len(got))
		}
	}
	r.sharedPrefix = 454
	r.pos = 256
	r.stream = new(BatchStream)
	if _, got := b.scanHeader(true, 212); got != nil {
		t.Error("saved another header without a cache hit")
	}
	r.stream.cached.Store(256)
	if _, got := b.scanHeader(true, 212); len(got) != 416 {
		t.Fatalf("restored branch saves %d rows, want 416", len(got))
	}
	for _, rows := range []int{160, 257} {
		if _, got := b.scanHeader(true, rows); got != nil {
			t.Errorf("unexpected checkpoint at %d rows", rows)
		}
	}
	r.pos = 0
	r.sharedPrefix = 300
	if _, got := b.scanHeader(false, 400); got != nil {
		t.Error("multi-client scan")
	}
	b.saveShared = true
	if _, got := b.scanHeader(true, 400); got != nil {
		t.Error("duplicate checkpoint")
	}
	b.saveShared = false
	d.model.blocks[0].moeBank = tailBank{}
	if _, got := b.scanHeader(true, 400); got != nil {
		t.Error("unsupported expert backend")
	}
}

func TestMergedHeaderBoundary(t *testing.T) {
	const chunk = 256
	d := &batchedMetalDecoder{paged: &metalPagedKV{}, model: &Decoder{
		qwen35: &qwen35Decoder{mlx4Experts: true, prefillRows: 512},
		blocks: []block{{moeBank: tailBank{grouped: true}}}, topK: 8, nExperts: 256,
	}}
	for _, tc := range []struct {
		header, end, queued, want int
	}{
		{287, 320, 0, chunk}, // no additional shared page
		{288, 288, 0, chunk},
		{288, 289, 0, chunk},
		{319, 360, 0, chunk}, // keep one page for the resumed projections
		{320, 321, 0, 321},
		{330, 345, 0, 345},
		{454, 468, 0, 468},
		{511, 512, 0, 512},
		{454, 513, 0, chunk},   // beyond the second chunk
		{454, 468, 256, chunk}, // required branch at the first boundary
		{454, 468, 320, chunk}, // queued branch inside the second chunk
	} {
		r := &scheduledBatchRequest{
			seq: &metalBatchSequence{decoder: d}, reusePrompt: true,
			sharedPrefix: tc.header, queuedPrefix: tc.queued,
			history: make([]int, tc.end+1), promptLen: tc.end + 1,
			stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
		step := batchIteration{mixed: d, mergeRows: 2048, checkpointSpacing: 512, checkpointSlots: 2}
		step.build([]*scheduledBatchRequest{r}, 512, chunk, 32, true, false, 2048)
		if !step.saveShared || len(step.groups[0]) != tc.want || (step.mergeChunk == chunk) != (tc.want > chunk) {
			t.Errorf("%+v: shared %t, %d rows, merge chunk %d", tc, step.saveShared, len(step.groups[0]), step.mergeChunk)
		}
	}
}

func TestMergedHeaderSlotSelection(t *testing.T) {
	b := &batchedMetalDecoder{
		slots:    make([]*metalBatchSequence, 4),
		prefixes: make([]metalSlotPrefix, 4),
		paged:    &metalPagedKV{pages: [][]uint32{{0}, {1}, {2}, nil}},
	}
	for i := range 3 {
		b.prefixes[i] = metalSlotPrefix{used: uint64(i + 1), live: make([]int, 32)}
	}
	check := func(limit, want int) {
		t.Helper()
		if got := b.checkpointSlot(limit); got != want {
			t.Fatalf("slot %d, want %d", got, want)
		}
	}
	check(512, 3) // empty
	b.slots[3] = new(metalBatchSequence)
	check(0, -1) // ordinary parking protects unrelated histories
	check(512, 0)
	b.prefixes[0].live = make([]int, 513)
	check(512, 1)
	b.prefixes[1].blocks = []metalBlockCheckpoint{{}}
	check(512, -1) // newest and long unrelated histories stay intact
}

func TestDenseSharedScanEligibility(t *testing.T) {
	for _, tc := range []struct {
		name string
		want int
	}{
		{"dense", 256}, {"longer", 320}, {"too-short", 0}, {"private", 0}, {"busy", 0},
		{"resumed", 0}, {"media", 0}, {"adapter", 0}, {"control", 0}, {"mtp", 0},
		{"contiguous", 0}, {"scratch", 0}, {"qwen4", 0}, {"routed", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{paged: &metalPagedKV{}, model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 512}}}
			r := &scheduledBatchRequest{reusePrompt: true, sharedPrefix: 256, history: make([]int, 351)}
			b := batchIteration{mixed: d, checkpointSpacing: 512, checkpointSlots: 2, prefill: []*scheduledBatchRequest{r}}
			switch tc.name {
			case "longer":
				r.sharedPrefix = 330
			case "too-short":
				r.sharedPrefix = 255
			case "private":
				r.reusePrompt = false
			case "resumed":
				r.pos = 256
				r.stream = new(BatchStream)
				r.stream.cached.Store(256)
				r.sharedPrefix = 330
			case "media":
				r.media = []mediaSpan{{}}
			case "adapter":
				d.lora = new(metalLoRA)
			case "control":
				d.control = []buffer{nil}
			case "mtp":
				d.mtp = new(metalBatchMTP)
			case "contiguous":
				d.paged = nil
			case "scratch":
				d.model.qwen35.prefillRows = 256
			case "qwen4":
				d.model.qwen35.qwen4 = new(qwen4Decoder)
			case "routed":
				d.model.nExperts = 256
			}
			dec, prefix := b.scanHeader(tc.name != "busy", 350-r.pos)
			if len(prefix) != tc.want || (dec != nil) != (tc.want > 0) {
				t.Fatalf("got %d rows, want %d", len(prefix), tc.want)
			}
		})
	}
}

func TestMidpointCheckpointPriority(t *testing.T) {
	for _, tc := range []struct {
		depth, stop, queued, shared int
		want                        checkpointKind
	}{
		{2, 1024, 0, 0, periodicCheckpoint},
		{3, 512, 0, 0, periodicCheckpoint},
		{3, 1024, 0, 0, midpointCheckpoint},
		{3, 1024, 1024, 0, branchCheckpoint},
		{3, 1024, 0, 1024, sharedCheckpoint},
		{3, 2048, 0, 0, tailCheckpoint},
	} {
		seq := new(mergeSequence)
		r := &scheduledBatchRequest{seq: seq, history: make([]int, 2080), pos: tc.stop - 512, reusePrompt: true, queuedPrefix: tc.queued, sharedPrefix: tc.shared}
		step := batchIteration{mixed: &batchedMetalDecoder{replayDepth: tc.depth}, prefill: []*scheduledBatchRequest{r}, groups: [][]int32{make([]int32, 512)}, checkpointSpacing: 512, checkpointSlots: 13}
		step.advancePrefill(0)
		if len(seq.saved) != 1 || seq.saved[0] != (savedStop{tc.stop, tc.want}) {
			t.Fatalf("%+v: saved %+v", tc, seq.saved)
		}
	}
}

func TestMidpointCheckpointCoverage(t *testing.T) {
	// For a 3104-token prompt the middle interval ends at row 2048,
	// while its scheduled midpoint is row 1536.
	const end = 3103
	for _, tc := range []struct {
		depth, queued int
		want          []int
	}{
		{2, 0, []int{1024, 2048, 2560, 3072}},
		{3, 0, []int{1024, 1536, 2560, 3072}},
		{3, 512, []int{1536, 2560, 3072}},
	} {
		step := batchIteration{mixed: &batchedMetalDecoder{replayDepth: tc.depth}, checkpointSlots: 5, checkpointLimit: 32, checkpointSpacing: 512}
		var got []int
		for pos := tc.queued; pos < end; {
			pos = step.nextQwenPromptCheckpoint(pos, end)
			if pos < end && step.keepPromptCheckpoint(pos, end, tc.queued) {
				got = append(got, pos)
			}
		}
		if !slices.Equal(got, tc.want) {
			t.Fatalf("depth %d queued %d got %v want %v", tc.depth, tc.queued, got, tc.want)
		}
	}
}

func TestMidpointPreservesCheckpointCount(t *testing.T) {
	d := &batchedMetalDecoder{}
	for capacity := 3; capacity <= 13; capacity++ {
		for _, limit := range []int{0, 3, 7, 32} {
			for end := 1024; end <= 32768; end += 31 {
				step := batchIteration{checkpointSlots: capacity, checkpointLimit: limit, checkpointSpacing: 512}
				var before, after int
				step.mixed = d
				for pos := 0; pos < end; {
					pos = step.nextQwenPromptCheckpoint(pos, end)
					if pos == end {
						break
					}
					d.replayDepth = 2
					if step.keepPromptCheckpoint(pos, end, 0) {
						before++
					}
					d.replayDepth = 3
					if step.keepPromptCheckpoint(pos, end, 0) {
						after++
					}
				}
				if before != after {
					t.Fatalf("capacity %d limit %d length %d saved %d instead of %d", capacity, limit, end, after, before)
				}
			}
		}
	}
}
