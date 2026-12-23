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

func (p *mergeProbe) prefillMergedExperts(_ gpudecode.BatchSequence, prompt []int32, chunk int) error {
	p.passes++
	for range len(prompt) / chunk {
		p.chunks = append(p.chunks, chunk)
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
