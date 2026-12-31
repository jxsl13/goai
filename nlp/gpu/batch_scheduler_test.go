package gpu

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type schedulerTestSequence struct {
	owner *schedulerTestDecoder
	pos   int
}

func (s *schedulerTestSequence) Len() int { return s.pos }
func (s *schedulerTestSequence) Release() { s.owner.active-- }

type schedulerTestDecoder struct {
	slots, active int
	closed        bool
}

func (d *schedulerTestDecoder) Ctx() int { return 64 }
func (d *schedulerTestDecoder) NewSequence() gpudecode.BatchSequence {
	if d.active == d.slots {
		return nil
	}
	d.active++
	return &schedulerTestSequence{owner: d}
}

func (d *schedulerTestDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	out := make([]int32, len(tokens))
	for i, token := range tokens {
		seq := active[i].(*schedulerTestSequence)
		seq.pos++
		out[i] = token + 1
	}
	return out, nil
}

func (d *schedulerTestDecoder) Logits([]gpudecode.BatchSequence, []int32) (gpudecode.BatchLogits, error) {
	return nil, errors.New("test decoder only supports greedy sampling")
}

func (d *schedulerTestDecoder) Close() { d.closed = true }

func ExampleBatchScheduler() {
	var mode SpeculativeMode = SpeculativeOff
	scheduler, err := NewBatchScheduler(&schedulerTestDecoder{slots: 2}, BatchSchedulerConfig{
		TokenBudget: 8,
		Speculative: mode,
	})
	if err != nil {
		panic(err)
	}
	defer scheduler.Close()

	ctx := context.Background()
	var stream *BatchStream
	stream, err = scheduler.Submit(ctx, BatchRequest{Prompt: []int{4}, MaxNew: 2})
	if err != nil {
		panic(err)
	}
	first, err := stream.Next(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(first)
	fmt.Println(stream.CachedPromptTokens())
	fmt.Println(stream.SpeculationStats().Proposed)
	for {
		var token BatchToken
		token, err := stream.NextToken(ctx)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		fmt.Println(token.ID)
		var scores []TokenLogprob = token.Logprobs
		for _, score := range scores {
			fmt.Printf("%d: %.3f\n", score.ID, score.Logprob)
		}
	}
	scheduler.Close()
	var metrics BatchMetrics = scheduler.Metrics()
	fmt.Println(metrics.Generated)
	// Output:
	// 5
	// 0
	// 0
	// 6
	// 2
}

func TestBatchSchedulerBackpressureAndLateAdmission(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	dec := &schedulerTestDecoder{slots: 2}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{MaxWaiting: 2})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	first, err := s.Submit(ctx, BatchRequest{Prompt: []int{9, 10}, MaxNew: 7})
	if err != nil {
		t.Fatal(err)
	}
	if token, err := first.Next(ctx); err != nil || token != 11 {
		t.Fatalf("first token = %d, %v", token, err)
	}
	// Leave the first stream unread while the later request runs.
	late, err := s.Submit(ctx, BatchRequest{Prompt: []int{4}, MaxNew: 2})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []int{5, 6} {
		if got, err := late.Next(ctx); err != nil || got != want {
			t.Fatalf("late token = %d, %v, want %d", got, err, want)
		}
	}
	if _, err := late.Next(ctx); err != io.EOF {
		t.Fatalf("late terminal error = %v", err)
	}
	var rest []int
	for {
		token, err := first.Next(ctx)
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		rest = append(rest, token)
	}
	if !slices.Equal(rest, []int{12, 13, 14, 15, 16, 17}) {
		t.Fatalf("remaining tokens = %v", rest)
	}
	s.Close()
	if !dec.closed || dec.active != 0 {
		t.Fatal("scheduler did not release its decoder and slots")
	}
}

func TestBatchSchedulerCancellationAndQueueLimit(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{MaxWaiting: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	runCtx, stopRun := context.WithCancel(ctx)
	defer stopRun()
	first, err := s.Submit(runCtx, BatchRequest{Prompt: []int{1}, MaxNew: 10})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := first.Next(ctx); err != nil {
		t.Fatal(err)
	}
	queued, err := s.Submit(ctx, BatchRequest{Prompt: []int{40}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Submit(ctx, BatchRequest{Prompt: []int{2}, MaxNew: 1}); !errors.Is(err, ErrBatchQueueFull) {
		t.Fatalf("full queue = %v", err)
	}
	stopRun()
	if got, err := queued.Next(ctx); err != nil || got != 41 {
		t.Fatalf("queued token = %d, %v", got, err)
	}
	for {
		if _, err := first.Next(ctx); err != nil {
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("cancelled stream = %v", err)
			}
			break
		}
	}
}

func TestBatchSchedulerRecomputePreemption(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{
		Preempt: func(m BatchMetrics) bool { return m.Waiting > 0 },
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	first, err := s.Submit(ctx, BatchRequest{Prompt: []int{1, 2}, MaxNew: 5})
	if err != nil {
		t.Fatal(err)
	}
	if token, err := first.Next(ctx); err != nil || token != 3 {
		t.Fatalf("first token = %d, %v", token, err)
	}
	late, err := s.Submit(ctx, BatchRequest{Prompt: []int{20}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	if token, err := late.Next(ctx); err != nil || token != 21 {
		t.Fatalf("preempting request token = %d, %v", token, err)
	}
	if _, err := late.Next(ctx); err != io.EOF {
		t.Fatalf("preempting request terminal error = %v", err)
	}
	for _, want := range []int{4, 5, 6, 7} {
		if got, err := first.Next(ctx); err != nil || got != want {
			t.Fatalf("resumed token = %d, %v, want %d", got, err, want)
		}
	}
	if _, err := first.Next(ctx); err != io.EOF {
		t.Fatalf("resumed stream terminal error = %v", err)
	}
}

func TestMetalPredictPrompt(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, shortPrefillTile: 64}
	for _, rows := range []int{2, 32, 33, 34, 48, 49, 50, 64, 65} {
		if d.predictPrompt(rows, 0, false) != (rows <= 64 && rows != 33) || d.predictPrompt(rows, 0, true) != (rows <= 64) {
			t.Errorf("unexpected prefill policy for %d rows", rows)
		}
	}
	d.paged = &metalPagedKV{}
	for _, width := range []int{2560, 4096} {
		d.model.d = width
		if !d.predictPrompt(33, 0, false) || d.predictPrompt(33, 1, false) {
			t.Errorf("width %d: expected joint scoring only on a fresh 33-row prompt", width)
		}
	}
	d.paged.layout.q8 = true
	if d.predictPrompt(33, 0, false) {
		t.Error("unexpected joint scoring with Q8 KV")
	}
}

func TestCompleteMLAPromptSampling(t *testing.T) {
	for _, tc := range []struct {
		pos, rows, width, budget, want int
		long                           bool
	}{
		{0, 2048, 2048, 2048, 2048, false},
		{0, 2048, 2048, 2047, 2047, false},
		{0, 2048, 1024, 2048, 2047, false},
		{0, 1024, 2048, 2048, 1023, false},
		{1024, 1024, 1024, 2048, 1024, false},
		{4096, 1023, 2048, 2048, 1022, false},
		{4096, 1024, 2048, 2048, 1023, false},
		{4096, 2048, 2048, 2048, 2047, false},
		{4096, 2047, 2048, 2048, 2046, false},
		{32767, 1024, 2048, 2048, 1023, true},
		{32768, 2048, 2048, 2048, 2047, false},
		{32768, 2048, 2048, 2048, 2048, true},
		{63488, 2048, 2048, 2048, 2048, true},
		{63489, 2048, 2048, 2048, 2047, true},
	} {
		d := &batchedMetalDecoder{model: &Decoder{mlaLongPrefill: tc.long}, mlaPrefillRows: tc.width}
		if d.predictPrompt(tc.rows, tc.pos, true) {
			t.Fatalf("draft used a wide sampling tile: %+v", tc)
		}
		for _, logprobs := range []int{-1, 3} {
			length := tc.pos + tc.rows
			r := &scheduledBatchRequest{
				history: make([]int, length), pos: tc.pos, promptLen: length, end: length + 1,
				logprobs: logprobs, stream: &BatchStream{tokens: make(chan BatchToken, 1)},
			}
			step := batchIteration{mixed: d}
			step.build([]*scheduledBatchRequest{r}, tc.budget, tc.budget, tc.budget, true, true, length+1)
			if got := len(step.groups[0]); got != tc.want {
				t.Errorf("logprobs %d, %+v: used %d rows", logprobs, tc, got)
			}
		}
	}
}

func TestRoutedPromptSamplingBudget(t *testing.T) {
	dec := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 1024}, nExperts: 256}, paged: &metalPagedKV{}, sampleRowLimit: 12}
	for _, tc := range []struct {
		pos, rows, budget int
		reuse, draft      bool
		want              int
	}{
		{0, 2, 2, false, false, 2}, {0, 8, 8, true, false, 8}, {0, 12, 12, false, false, 12},
		{0, 13, 13, false, false, 12}, {0, 12, 11, false, false, 11}, {0, 8, 8, false, true, 7},
		{20, 4, 4, true, false, 3}, {20, 12, 12, false, false, 11},
	} {
		step := batchIteration{mixed: dec, checkpointSpacing: qwenPromptCheckpointTokens, draft: &DraftModel{}}
		length := tc.pos + tc.rows
		r := &scheduledBatchRequest{history: make([]int, length), pos: tc.pos, promptLen: length, end: length + 1, logprobs: -1, reusePrompt: tc.reuse, drafts: tc.draft, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
		step.build([]*scheduledBatchRequest{r}, tc.budget, tc.budget, tc.budget, true, true, 64)
		if got := len(step.groups[0]); got != tc.want {
			t.Errorf("%+v: recorded %d rows", tc, got)
		}
	}
}

func TestRecurrentGreedyPrefillBudget(t *testing.T) {
	dec := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{}}, shortPrefillTile: 64}
	for _, tc := range []struct {
		rows         int
		reuse, draft bool
		want         int
	}{
		{8, false, false, 8}, {8, true, false, 7}, {8, false, true, 7},
		{32, false, false, 32}, {33, false, false, 32}, {34, false, false, 34},
		{48, false, false, 48}, {49, false, false, 48}, {50, false, false, 50},
		{64, false, false, 64}, {65, false, false, 64},
	} {
		step := batchIteration{mixed: dec, checkpointSpacing: qwenPromptCheckpointTokens, draft: &DraftModel{}}
		r := &scheduledBatchRequest{
			history: make([]int, tc.rows), promptLen: tc.rows, end: tc.rows + 1,
			logprobs: -1, reusePrompt: tc.reuse, drafts: tc.draft,
			stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
		step.build([]*scheduledBatchRequest{r}, 128, 128, 32, true, true, 128)
		if got := len(step.groups[0]); got != tc.want {
			t.Errorf("%+v: got %d rows", tc, got)
		}
	}
}

func TestPrefillSamplingRow(t *testing.T) {
	request := func() *scheduledBatchRequest {
		return &scheduledBatchRequest{
			history: []int{1, 2, 3, 4}, promptLen: 4, end: 6, logprobs: -1,
			stream: &BatchStream{tokens: make(chan BatchToken, 1)},
		}
	}
	for _, tc := range []struct {
		name   string
		change func(*scheduledBatchRequest)
		rows   int
	}{
		{"ordinary", nil, 4},
		{"lookup", func(r *scheduledBatchRequest) { r.lookup = new(promptLookupGate) }, 4},
		{"sampling", func(r *scheduledBatchRequest) { r.sampler = &nlp.Sampler{Temperature: 1} }, 4},
		{"scores", func(r *scheduledBatchRequest) { r.logprobs = 0 }, 4},
		{"bias", func(r *scheduledBatchRequest) { r.logitBias = map[int]float32{1: 2} }, 4},
		{"mtp", func(r *scheduledBatchRequest) { r.mtp = true }, 3},
		{"partial", func(r *scheduledBatchRequest) { r.pos = 1 }, 3},
		{"partial draft", func(r *scheduledBatchRequest) { r.pos, r.drafts = 1, true }, 2},
		{"partial preempted", func(r *scheduledBatchRequest) { r.pos, r.preempted = 1, true }, 2},
		{"full context", func(r *scheduledBatchRequest) { r.end = 4; r.deferredTokens = 2 }, 3},
		{"resumed", func(r *scheduledBatchRequest) { r.promptLen = 3 }, 3},
	} {
		r := request()
		if tc.change != nil {
			tc.change(r)
		}
		b := batchIteration{mixed: &batchedMetalDecoder{model: &Decoder{}, shortPrefillTile: 4}}
		b.build([]*scheduledBatchRequest{r}, 4, 4, 4, true, false, 8)
		if got := len(b.groups[0]); got != tc.rows {
			t.Errorf("%s: built %d rows, want %d", tc.name, got, tc.rows)
		}
	}
	b := batchIteration{mixed: &batchedMetalDecoder{model: &Decoder{}, shortPrefillTile: 4}}
	b.build([]*scheduledBatchRequest{request(), request()}, 8, 8, 8, true, false, 8)
	if len(b.prefill) != 2 || len(b.groups[0]) != 3 || len(b.groups[1]) != 3 {
		t.Fatalf("concurrent prompts must reserve their sampling rows: %v", b.groups)
	}
}

func TestGreedyPrefillSuffix(t *testing.T) {
	dec := &lookupTestDecoder{schedulerTestDecoder{slots: 1}}
	seq := dec.NewSequence().(*schedulerTestSequence)
	defer seq.Release()
	seq.pos = 3
	r := &scheduledBatchRequest{
		ctx: t.Context(), seq: seq, pos: seq.pos, history: []int{1, 2, 3, 4, 5, 6, 7},
		promptLen: 7, end: 9, logprobs: -1, reusePrompt: true,
		stream: &BatchStream{tokens: make(chan BatchToken, 1)},
	}
	step := batchIteration{mixed: &batchedMetalDecoder{model: &Decoder{}, shortPrefillTile: 4}}
	running := []*scheduledBatchRequest{r}
	step.build(running, 3, 4, 4, true, false, 32)
	if got := len(step.groups[0]); got != 3 {
		t.Fatalf("three-row budget built %d rows", got)
	}
	step.checkpointSpacing = qwenPromptCheckpointTokens
	step.build(running, 4, 4, 4, true, false, 32)
	if got := len(step.groups[0]); got != 3 {
		t.Fatalf("recurrent suffix built %d rows", got)
	}
	step.checkpointSpacing = 0
	step.build(running, 4, 4, 4, true, false, 32)
	if !slices.Equal(step.groups[0], []int32{4, 5, 6, 7}) {
		t.Fatalf("suffix rows %v", step.groups[0])
	}
	if err := step.execute(dec, dec, true, SpeculativeOff); err != nil {
		t.Fatal(err)
	}
	if r.pos != 7 || seq.Len() != 7 || step.metrics.PrefillTokens != 3 || step.metrics.Generated != 1 {
		t.Fatalf("position %d, sequence %d, metrics %+v", r.pos, seq.Len(), step.metrics)
	}
	if got := (<-r.stream.tokens).ID; got != 8 {
		t.Fatalf("first token %d, want 8", got)
	}
}

func TestGroupedPrefillSharesRowsAcrossPrompts(t *testing.T) {
	running := make([]*scheduledBatchRequest, 4)
	for i, length := range []int{9, 512, 512, 512} {
		running[i] = &scheduledBatchRequest{
			history: make([]int, length),
			stream:  &BatchStream{tokens: make(chan BatchToken, 1)},
		}
	}
	var step batchIteration
	step.build(running, 512, 256, 128, true, true, 512)
	want := []int{8, 83, 83, 82}
	if len(step.prefill) != len(want) {
		t.Fatalf("got %d prompt groups, want %d", len(step.prefill), len(want))
	}
	for i, group := range step.groups[:len(step.prefill)] {
		if len(group) != want[i] {
			t.Fatalf("prompt %d got %d rows, want %d", i, len(group), want[i])
		}
	}
	running[0].pos = len(running[0].history) - 1
	step.build(running, 512, 256, 32, true, true, 512)
	if len(step.ready) != 1 || len(step.prefill) != 1 || len(step.groups[1]) != 32 {
		t.Fatalf("with active decode got %d decode rows and %d prompt groups, want one decode row and one 32-row prompt group", len(step.ready), len(step.prefill))
	}
}

func TestMappedQwenShortPromptBudget(t *testing.T) {
	dec := &batchedMetalDecoder{
		model:            &Decoder{qwen35: &qwen35Decoder{}},
		paged:            &metalPagedKV{},
		shortPrefillTile: 64,
	}
	for _, tc := range []struct{ active, limit, pending, want int }{
		{8, 31, 31, 24}, {9, 31, 31, 15}, {12, 31, 19, 12},
		{15, 31, 19, 9}, {16, 32, 32, 8}, {17, 32, 32, 32},
		{16, 4, 4, 4}, {16, 64, 19, 64}, {15, 31, 32, 17},
		{16, 32, 33, 32},
	} {
		if got := dec.mixedPromptRows(tc.active, tc.limit, tc.pending); got != tc.want {
			t.Errorf("%+v: got %d prompt rows", tc, got)
		}
	}
}

func TestMappedQwenLongPromptBudget(t *testing.T) {
	dec := &batchedMetalDecoder{
		model:            &Decoder{qwen35: &qwen35Decoder{}},
		paged:            &metalPagedKV{},
		shortPrefillTile: 64,
	}
	for _, tc := range []struct{ active, limit, want int }{
		{5, 32, 27}, {7, 31, 25}, {8, 31, 24}, {8, 32, 24},
		{8, 16, 16}, {8, 64, 64}, {9, 31, 31}, {15, 32, 32},
	} {
		if got := dec.mixedPromptRows(tc.active, tc.limit, 8192); got != tc.want {
			t.Errorf("%+v: got %d prompt rows", tc, got)
		}
	}
}

func TestQwenMixedPromptBudget(t *testing.T) {
	dec := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{}}, paged: &metalPagedKV{}}
	step := batchIteration{mixed: dec}
	running := make([]*scheduledBatchRequest, 18)
	for i := range running {
		running[i] = &scheduledBatchRequest{history: []int{1}, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	}
	prompt := running[len(running)-1]
	prompt.history = make([]int, 129)
	for _, tc := range []struct{ active, limit, want int }{
		{1, 32, 31}, {2, 32, 30}, {4, 32, 28}, {5, 32, 32}, {8, 32, 32},
		{1, 16, 16}, {2, 64, 64}, {4, 28, 28},
	} {
		step.build(running[17-tc.active:], 256, 128, tc.limit, true, true, 256)
		if len(step.ready) != tc.active || len(step.prefill) != 1 || len(step.groups[tc.active]) != tc.want {
			t.Fatalf("long prompt %+v: %d active rows, groups %v", tc, len(step.ready), step.groups[:len(step.seqs)])
		}
	}
	step.build(running[2:], 256, 128, 32, true, true, 256)
	if len(step.groups[15]) != 32 {
		t.Fatal("long prompt lost prefill capacity")
	}
	step.build(running[17:], 256, 128, 32, true, true, 256)
	if len(step.groups[0]) != 128 {
		t.Fatal("standalone prefill was limited")
	}
	prompt.pos = 96
	for _, tc := range []struct{ active, chunk, budget, want int }{
		{1, 32, 256, 31}, {8, 32, 256, 24}, {15, 32, 256, 17}, {16, 32, 256, 16}, {17, 32, 256, 32},
		{15, 8, 256, 8}, {15, 32, 19, 4}, {15, 64, 256, 32},
	} {
		step.build(running[17-tc.active:], tc.budget, 128, tc.chunk, true, true, 256)
		if len(step.ready) != tc.active || len(step.prefill) != 1 || len(step.groups[tc.active]) != tc.want {
			t.Fatalf("%+v: got %d active rows and groups %v", tc, len(step.ready), step.groups[:len(step.seqs)])
		}
	}
	// Share a long prompt when it needs the same number of iterations
	// at the narrower width. Exercise both calibrated and default limits.
	for _, tc := range []struct{ active, limit, pending, want int }{
		{5, 32, 54, 27}, {5, 32, 55, 32},
		{8, 31, 48, 24}, {8, 31, 49, 31},
		{8, 31, 63, 24}, {8, 32, 64, 32},
		{8, 32, 72, 24}, {8, 32, 73, 32},
		{15, 32, 34, 17}, {15, 32, 35, 32},
		{16, 31, 32, 16}, {16, 32, 33, 32},
	} {
		prompt.pos = len(prompt.history) - 1 - tc.pending
		step.build(running[17-tc.active:], 256, 128, tc.limit, true, true, 256)
		if got := len(step.groups[tc.active]); got != tc.want {
			t.Errorf("%+v: got %d prompt rows", tc, got)
		}
	}
	prompt.pos = 96
	// A backpressured stream consumes no row in the combined projection.
	running[15].stream.tokens <- BatchToken{}
	step.build(running[15:], 256, 128, 32, true, true, 256)
	if len(step.ready) != 1 || len(step.groups[1]) != 31 {
		t.Fatalf("blocked stream reduced the prompt budget: %v", step.groups[:len(step.seqs)])
	}
	for _, other := range []*batchedMetalDecoder{
		{model: &Decoder{}, paged: dec.paged},
		{model: dec.model}, {model: dec.model, paged: dec.paged, mtp: &metalBatchMTP{}},
		{model: &Decoder{qwen35: &qwen35Decoder{}, moe: true}, paged: dec.paged},
	} {
		if got := other.mixedPromptRows(15, 32, 32); got != 32 {
			t.Errorf("unrelated decoder limited prompt to %d", got)
		}
	}
}

func TestRecurrentCheckpointSpacing(t *testing.T) {
	for _, tc := range []struct {
		request, interval, pos, end, want int
	}{
		{0, 512, 0, 511, 511},
		{0, 512, 512, 569, 544},
		{1, 32, 0, 121, 32},
		{33, 64, 47, 150, 64},
		{65, 96, 96, 221, 192},
		{128, 128, 128, 169, 160},
		{1024, 1024, 0, 529, 512},
		{1024, 1024, 512, 529, 529},
	} {
		s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{CheckpointInterval: tc.request})
		if err != nil {
			t.Fatal(err)
		}
		s.Close()
		step := batchIteration{checkpointSpacing: s.cfg.CheckpointInterval}
		if got := step.nextQwenPromptCheckpoint(tc.pos, tc.end); step.checkpointSpacing != tc.interval || got != tc.want {
			t.Errorf("%+v: interval %d, next %d", tc, step.checkpointSpacing, got)
		}
	}
	for _, invalid := range []int{-1, math.MaxInt} {
		s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{CheckpointInterval: invalid})
		if err == nil {
			s.Close()
			t.Errorf("accepted interval %d", invalid)
		}
	}
}

func TestCheckpointLimitSkipsDiscardedStops(t *testing.T) {
	for _, tc := range []struct {
		limit, end int
		want       []int
	}{
		{-1, 257, []int{257}},
		{1, 257, []int{257}},
		{2, 257, []int{256, 257}},
		{3, 257, []int{192, 256, 257}},
		{3, 256, []int{128, 192, 256}},
		{3, 224, []int{128, 192, 224}},
		{3, 225, []int{192, 224, 225}},
		{0, 225, []int{64, 128, 192, 224, 225}},
	} {
		step := batchIteration{checkpointSpacing: 64, checkpointLimit: tc.limit}
		pos := 0
		for _, want := range tc.want {
			got := step.nextQwenPromptCheckpoint(pos, tc.end)
			if got != want {
				t.Fatalf("limit %d end %d after %d: got %d, want %d", tc.limit, tc.end, pos, got, want)
			}
			pos = got
		}
	}
	if s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, BatchSchedulerConfig{MaxCheckpoints: -2}); err == nil {
		s.Close()
		t.Fatal("accepted invalid checkpoint limit")
	}
}

func TestCheckpointBudgetCoverage(t *testing.T) {
	for _, tc := range []struct {
		capacity, limit, end int
		want                 []int
	}{
		{5, 32, 4096, []int{1024, 2048, 3072, 3584, 4096}},
		{5, 0, 4096, []int{1024, 2048, 3072, 3584, 4096}},
		{5, 32, 8191, []int{2560, 5120, 7680, 8160, 8191}},
		{5, 3, 4096, []int{3072, 3584, 4096}},
		{5, 32, 1541, []int{512, 1024, 1536, 1541}},
		{2, 32, 8191, []int{8160, 8191}},
		{1, 32, 8191, []int{8191}},
		{5, -1, 4096, []int{4096}},
	} {
		step := batchIteration{checkpointSpacing: 512, checkpointLimit: tc.limit, checkpointSlots: tc.capacity}
		var got []int
		for pos := 0; pos < tc.end; {
			next := step.nextQwenPromptCheckpoint(pos, tc.end)
			if next <= pos || next > tc.end {
				t.Fatalf("invalid stop %d after %d", next, pos)
			}
			if next == tc.end || step.keepPromptCheckpoint(next, tc.end, 0) {
				got = append(got, next)
			}
			pos = next
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("capacity %d limit %d end %d: got %v, want %v", tc.capacity, tc.limit, tc.end, got, tc.want)
		}
	}
}

func TestQueuedCheckpointReservation(t *testing.T) {
	// Count only snapshots written after the branch. Older states may
	// use spare space until the next checkpoint displaces them.
	for _, limit := range []int{0, 2, 3, 5, 32} {
		for _, capacity := range []int{2, 3, 5} {
			b := batchIteration{checkpointSpacing: 64, checkpointLimit: limit, checkpointSlots: capacity}
			budget := capacity
			if limit != 0 {
				budget = min(limit, capacity)
			}
			for _, end := range []int{511, 512, 513, 1024} {
				for _, branch := range []int{32, 44, 64, 128, 257, 480} {
					count := 2 // queued branch and final prompt state
					for pos := branch; pos < end; {
						pos = b.nextQwenPromptCheckpoint(pos, end)
						if pos < end && b.keepPromptCheckpoint(pos, end, branch) {
							count++
						}
					}
					if count > budget {
						t.Errorf("limit=%d capacity=%d end=%d branch=%d: need %d snapshots, have %d", limit, capacity, end, branch, count, budget)
					}
				}
			}
		}
	}
}

func TestDenseMetalMixedPromptRows(t *testing.T) {
	dec := &batchedMetalDecoder{model: &Decoder{}, denseTile: 64}
	for _, tc := range []struct{ active, limit, pending, want int }{
		{1, 32, 113, 31}, {4, 32, 113, 28}, {5, 32, 113, 32}, {1, 32, 32, 32},
		{1, 112, 113, 111}, {3, 112, 109, 109}, {3, 112, 110, 112}, {3, 111, 113, 111},
		{1, 256, 113, 255}, {16, 256, 113, 240}, {32, 256, 1024, 224},
		{1, 256, 256, 256}, {16, 256, 241, 256}, {32, 256, 224, 224},
		{33, 256, 113, 256}, {1, 31, 512, 31}, {1, 255, 512, 255}, {0, 256, 512, 256},
	} {
		if got := dec.mixedPromptRows(tc.active, tc.limit, tc.pending); got != tc.want {
			t.Errorf("%+v: got %d prompt rows", tc, got)
		}
	}
	running := make([]*scheduledBatchRequest, 5)
	for i := range running {
		running[i] = &scheduledBatchRequest{history: make([]int, 114), stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	}
	running[0].pos = 113
	running[1].pos = 113
	running[1].stream.tokens <- BatchToken{}
	step := batchIteration{mixed: dec}
	step.build(running, 512, 512, 256, true, false, 2048)
	if len(step.ready) != 1 || len(step.prefill) != 3 || len(step.groups[1]) != 113 || len(step.groups[2]) != 113 || len(step.groups[3]) != 29 {
		t.Fatalf("unexpected mixed batch: ready=%d prompts=%d groups=%v", len(step.ready), len(step.prefill), step.groups)
	}
}

func TestDensePromptSamplingBoundaries(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, denseTile: 64}
	for _, rows := range []int{2, 8, 9, 16, 17, 32, 33, 48, 49, 64, 65, 112, 113, 114, 127, 128, 129} {
		want := rows < 128 && rows%8 != 1
		if d.predictPrompt(rows, 0, false) != want || d.predictPrompt(rows, 0, true) {
			t.Errorf("unexpected dense prefill policy at %d rows", rows)
		}
		d.cacheWeights = true
		if d.predictPrompt(rows, 0, false) {
			t.Errorf("cached projection changed at %d rows", rows)
		}
		d.cacheWeights = false
	}
}

func TestBlockedDecodePromptBudget(t *testing.T) {
	blocked := &scheduledBatchRequest{
		history: []int{1, 2}, pos: 1,
		stream: &BatchStream{tokens: make(chan BatchToken, 1)},
	}
	blocked.stream.tokens <- BatchToken{ID: 2}
	prompt := &scheduledBatchRequest{
		history: make([]int, 1024),
		stream:  &BatchStream{tokens: make(chan BatchToken, 1)},
	}
	running := []*scheduledBatchRequest{blocked, prompt}
	var step batchIteration
	step.build(running, 512, 512, 32, true, false, 2048)
	if len(step.ready) != 0 || len(step.prefill) != 1 || step.prefill[0] != prompt || len(step.groups[0]) != 512 {
		t.Fatalf("standalone prefill got %d ready streams and groups %v", len(step.ready), step.groups[:len(step.seqs)])
	}
	step.advancePrefill(0)
	<-blocked.stream.tokens
	step.build(running, 512, 512, 32, true, false, 2048)
	if len(step.ready) != 1 || step.ready[0] != blocked || len(step.prefill) != 1 || len(step.groups[1]) != 32 {
		t.Fatalf("resumed decode got %d ready streams and groups %v", len(step.ready), step.groups[:len(step.seqs)])
	}
}

func TestMTPPrefillFinishesShortSuffix(t *testing.T) {
	const group = 64
	request := func(rows int) *scheduledBatchRequest {
		return &scheduledBatchRequest{mtp: true, history: make([]int, rows+1), stream: &BatchStream{tokens: make(chan BatchToken, 4)}}
	}
	for _, tc := range []struct {
		name      string
		rows      int
		interrupt string
		wantFirst bool
	}{
		{"two groups left", 3 * group, "", true},
		{"partial final group", 2*group + 17, "", true},
		{"peer already streaming", 3 * group, "prior response", false},
		{"later arrivals", 3 * group, "later arrivals", true},
		{"one row over limit", 3*group + 1, "", false},
		{"target only", 3 * group, "target only", false},
		{"shorter peer fits", 3 * group, "shorter", false},
		{"shorter peer needs two groups", 3 * group, "shorter long", false},
		{"ready decode", 3 * group, "decode", false},
		{"removed request", 3 * group, "cancel", false},
		{"waiting for a prefix", 3 * group, "wait", false},
		{"preempted", 3 * group, "preempt", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first, peer := request(tc.rows), request(8*group)
			if tc.interrupt == "target only" {
				first.mtp = false
			}
			running := []*scheduledBatchRequest{first, peer}
			var step batchIteration
			admitted := time.Now()
			first.submitted, peer.submitted = admitted, admitted
			if tc.interrupt == "prior response" || tc.interrupt == "later arrivals" {
				started := admitted.Add(time.Millisecond)
				if tc.interrupt == "later arrivals" {
					started = admitted.Add(-time.Millisecond)
				}
				previous := request(1)
				previous.submitted = started.Add(-time.Second)
				step.emitToken(previous, 1, nil, started)
			}
			build := func() { step.build(running, group, group, 8, true, false, 1024) }
			build()
			if len(step.prefill) != 1 || step.prefill[0] != first {
				t.Fatal("expected the first round-robin turn")
			}
			step.advancePrefill(0)
			switch tc.interrupt {
			case "shorter":
				running = append(running, request(8))
			case "shorter long":
				running = append(running, request(group+1))
			case "decode":
				running = append(running, request(0))
			case "cancel":
				running = []*scheduledBatchRequest{peer, request(8 * group)}
			case "wait":
				step.prefillWait = []bool{true, false}
			case "preempt":
				first.preempted = true
			}
			build()
			if len(step.prefill) == 0 || (step.prefill[0] == first) != tc.wantFirst {
				t.Fatalf("unexpected second turn, first selected=%t", len(step.prefill) > 0 && step.prefill[0] == first)
			}
			if tc.interrupt == "shorter" {
				if len(step.prefill) != 1 || step.prefill[0] != running[2] || step.nextPrefill != 1 {
					t.Fatal("short arrival did not receive the extra turn with the original cursor intact")
				}
				step.advancePrefill(0)
				build()
				if len(step.ready) != 1 || step.ready[0] != running[2] || len(step.prefill) != 1 || step.prefill[0] != peer {
					t.Fatal("waiting peer lost its ordinary turn after the short arrival")
				}
			}
			if tc.interrupt == "shorter long" && step.prefill[0] != peer {
				t.Fatal("rotated past a waiting peer for a prompt requiring multiple groups")
			}
			if tc.interrupt == "decode" && len(step.ready) != 1 {
				t.Fatal("lost the ready decode row")
			}
			if tc.wantFirst {
				step.advancePrefill(0)
				build()
				if len(step.prefill) != 1 || step.prefill[0] != first {
					t.Fatal("rotated past the final group")
				}
				step.advancePrefill(0)
				build()
				if len(step.ready) != 1 || step.ready[0] != first || len(step.prefill) != 1 || step.prefill[0] != peer {
					t.Fatal("failed to sample and resume the waiting peer")
				}
			}
		})
	}
}

func TestMixedPrefillRotation(t *testing.T) {
	request := func(pending int) *scheduledBatchRequest {
		return &scheduledBatchRequest{history: make([]int, pending+1), stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
	}
	for _, tc := range []struct {
		name       string
		remaining  int
		checkpoint int
		finish     bool
	}{
		{"complete", 0, 0, false},
		{"short", 2, 0, true},
		{"boundary", 4, 0, true},
		{"long", 5, 0, false},
		{"recurrent", 2, 64, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first, next := request(32+tc.remaining), request(100)
			running := []*scheduledBatchRequest{request(0), first, next}
			step := batchIteration{mixed: &batchedMetalDecoder{model: &Decoder{}}, checkpointSpacing: tc.checkpoint}
			step.build(running, 64, 64, 32, true, false, 512)
			if len(step.prefill) != 1 || step.prefill[0] != first || len(step.groups[1]) != 32 {
				t.Fatal("wrong first prompt batch")
			}
			step.advancePrefill(1)
			step.build(running, 64, 64, 32, true, false, 512)
			if tc.finish {
				if !slices.Equal(step.prefill, []*scheduledBatchRequest{first, next}) || len(step.groups[1]) != tc.remaining || len(step.groups[2]) != 32-tc.remaining {
					t.Fatal("did not share the next step with the waiting prompt")
				}
				step.advancePrefill(1)
				if first.pos != len(first.history)-1 {
					t.Fatal("sampling token was consumed")
				}
			} else if len(step.prefill) != 1 || step.prefill[0] != next {
				t.Fatal("did not rotate to the next prompt")
			}
		})
	}
}

func TestDensePromptProjectionRows(t *testing.T) {
	b := batchedMetalDecoder{denseTile: 64}
	for _, tc := range []struct{ rows, selected, want int }{
		{31, 1, 31}, {32, 1, 8}, {32, 4, 8}, {32, 5, 32}, {96, 9, 16}, {114, 1, 8},
		{127, 4, 8}, {128, 1, 128}, {129, 1, 129}, {192, 4, 128}, {256, 16, 128},
		{257, 1, 257}, {448, 8, 128}, {512, 1, 512}, {64, 0, 64},
	} {
		if got := b.promptProjectionRows(tc.rows, tc.selected); got != tc.want {
			t.Errorf("%+v: projected %d rows", tc, got)
		}
	}
	for _, other := range []*batchedMetalDecoder{{}, {denseTile: 64, cacheWeights: true}} {
		if got := other.promptProjectionRows(64, 1); got != 64 {
			t.Errorf("unexpected projection reduction to %d", got)
		}
	}
}

func TestBatchDefersPromptsDuringDecode(t *testing.T) {
	request := func(n int) *scheduledBatchRequest {
		return &scheduledBatchRequest{history: make([]int, n), stream: &BatchStream{tokens: make(chan BatchToken, 2)}}
	}
	long, short, active, other := request(12), request(1), request(4), request(3)
	active.pos, other.pos = 3, 2
	active.lastToken, other.lastToken = time.Now(), time.Now()
	running := []*scheduledBatchRequest{long, active, short, other}
	for _, prefill := range []bool{false, true} {
		step := batchIteration{deferPrompts: true}
		step.build(running, 32, 32, 8, prefill, false, 64)
		if !slices.Equal(step.ready, []*scheduledBatchRequest{active, other}) || len(step.prefill) != 0 || len(step.tokens) != 2 {
			t.Fatalf("prefiller=%v: got %d ready, %d prompt groups", prefill, len(step.ready), len(step.prefill))
		}
	}
	// A stalled reader and a two-token draft with one free slot cannot
	// decode. Neither should prevent a pending prompt from making progress.
	active.stream.tokens <- BatchToken{}
	active.stream.tokens <- BatchToken{}
	other.mtp, other.end = true, 16
	other.stream.tokens <- BatchToken{}
	step := batchIteration{deferPrompts: true}
	step.build(running, 32, 32, 8, true, false, 64)
	if !slices.Equal(step.ready, []*scheduledBatchRequest{short}) || !slices.Equal(step.prefill, []*scheduledBatchRequest{long}) {
		t.Fatalf("stalled streams held up prompts: %d ready, %d prompt groups", len(step.ready), len(step.prefill))
	}
}

func TestRecurrentSampledPrefillBudget(t *testing.T) {
	dec := &batchedMetalDecoder{
		model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 64}},
		paged: &metalPagedKV{}, shortPrefillTile: 64,
	}
	step := batchIteration{mixed: dec, checkpointSpacing: qwenPromptCheckpointTokens}
	r := &scheduledBatchRequest{promptLen: 8, history: make([]int, 8), end: 9, logprobs: 2}
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("cold sampled prompt should fit")
	}
	r.reusePrompt = true
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("private replay checkpoint should fit inside prefill")
	}
	r.pos = 2
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("short extension should save its replay checkpoint")
	}
	r.pos, r.promptLen, r.history, r.end = 25, 33, make([]int, 33), 34
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("short extension should save a full-page checkpoint")
	}
	r.shift, r.deferredTokens = &ContextShift{Keep: 32}, 8
	if step.canSamplePrefill(r, 128) {
		t.Fatal("bypassed the private context-shift checkpoint")
	}
	r.shift, r.deferredTokens = nil, 0
	r.pos, r.promptLen, r.history, r.end = 0, 8, make([]int, 8), 9
	step.checkpointLimit = -1
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("disabled checkpoints still split the prompt")
	}
	r.pos = 2
	if !step.canSamplePrefill(r, 128) {
		t.Fatal("split a live extension with snapshots disabled")
	}
	r.pos = 0
	dec.model.qwen35.prefillRows = 7
	if step.canSamplePrefill(r, 128) {
		t.Fatal("crossed the recurrent scratch limit")
	}
	dec.model.qwen35.prefillRows = 8
	dec.mtp = new(metalBatchMTP)
	if step.canSamplePrefill(r, 128) {
		t.Fatal("bypassed MTP state")
	}
	dec.mtp = nil
	dec.paged = nil
	if step.canSamplePrefill(r, 128) {
		t.Fatal("selected paged sampling without a pool")
	}
}

func TestMetalPromptInputs(t *testing.T) {
	b := &batchedMetalDecoder{tokens: make([]int, 4), states: make([]uint32, 8)}
	tokens, states := b.promptInputs(qwen35BatchPrefillRows)
	if len(tokens) != 0 || len(states) != 0 {
		t.Fatal("nonempty staging slices")
	}
	tokens = append(tokens, 42)
	states = append(states, 3, 7)
	if b.tokens[0] != 42 || b.states[0] != 3 || b.states[1] != 7 {
		t.Fatal("staging did not reuse decode storage")
	}
	if got := testing.AllocsPerRun(100, func() {
		b.promptInputs(metalBatchTile)
		b.promptInputs(qwen35BatchPrefillRows)
	}); got != 0 {
		t.Fatalf("warmed staging allocated %g times", got)
	}
	if len(b.tokens) < qwen35BatchPrefillRows || len(b.states) < 2*qwen35BatchPrefillRows {
		t.Fatal("staging shortened decode storage")
	}
}

type prefillWidthDecoder struct {
	lookupTestDecoder
	widths []int
}

func (d *prefillWidthDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	rows := 0
	for _, p := range prompts {
		rows += len(p)
	}
	d.widths = append(d.widths, rows)
	return d.lookupTestDecoder.Prefill(active, prompts)
}

func TestSoloPrefillBatch(t *testing.T) {
	if _, err := newBatchScheduler(&schedulerTestDecoder{}, BatchSchedulerConfig{SoloPrefillBatch: -1}); err == nil {
		t.Fatal("negative solo prefill limit accepted")
	}
	for _, tc := range []struct {
		requests, solo int
		want           []int
	}{
		{1, 0, []int{4}},
		{1, 2, []int{2, 2}},
		{2, 2, []int{8}},
		{1, 16, []int{4}},
	} {
		d := &prefillWidthDecoder{}
		d.slots = 2
		s, err := newBatchScheduler(d, BatchSchedulerConfig{TokenBudget: 8, PrefillBatch: 8, SoloPrefillBatch: tc.solo})
		if err != nil {
			t.Fatal(err)
		}
		var streams []*BatchStream
		for range tc.requests {
			stream, err := s.Submit(t.Context(), BatchRequest{Prompt: []int{1, 2, 3, 4, 5}, MaxNew: 1})
			if err != nil {
				t.Fatal(err)
			}
			streams = append(streams, stream)
		}
		go s.run()
		for _, stream := range streams {
			if got, err := stream.Next(t.Context()); err != nil || got != 6 {
				t.Errorf("got %d, %v", got, err)
			}
		}
		s.Close()
		if !slices.Equal(d.widths, tc.want) {
			t.Errorf("%d requests, solo %d: got %v, want %v", tc.requests, tc.solo, d.widths, tc.want)
		}
	}
}

type shortSampleGate struct {
	gpudecode.Weight
	rows int
}

func (g shortSampleGate) ShortPromptSampleRows() int { return g.rows }

func TestFreshDensePromptSampling(t *testing.T) {
	d := &Decoder{d: 4096, qwen35: &qwen35Decoder{prefillRows: 512}, blocks: make([]block, 32)}
	for i := range d.blocks {
		d.blocks[i].wG = quantLinear{w: shortSampleGate{rows: 64}}
	}
	limit := d.shortPromptSampleRows()
	if limit != 64 {
		t.Fatalf("got %d rows", limit)
	}
	d.blocks[31].wG = quantLinear{w: shortSampleGate{rows: 12}}
	if d.shortPromptSampleRows() != 12 {
		t.Fatal("ignored narrower last gate")
	}
	d.blocks[31].wG = quantLinear{}
	if d.shortPromptSampleRows() != 0 {
		t.Fatal("accepted unsupported last gate")
	}
	b := &batchedMetalDecoder{model: d, paged: &metalPagedKV{}, sampleRowLimit: limit}
	for n := 1; n <= limit+1; n++ {
		want := n >= 2 && n <= limit
		if b.predictPrompt(n, 0, false) != want || b.predictPrompt(n, 31, false) != want || b.predictPrompt(n, 31, true) || b.predictPrompt(n, 0, true) {
			t.Errorf("wrong dense prompt policy at %d", n)
		}
	}
	b.mtp = new(metalBatchMTP)
	if b.predictPrompt(8, 0, false) {
		t.Fatal("accepted MTP")
	}
	b.mtp = nil
	step := batchIteration{mixed: b, checkpointSpacing: 512}
	r := &scheduledBatchRequest{history: make([]int, 8), promptLen: 8, end: 16, logprobs: -1, reusePrompt: true}
	if !step.canSamplePrefill(r, 64) {
		t.Fatal("missed a fresh prompt")
	}
	r.media = []mediaSpan{{}}
	if step.canSamplePrefill(r, 64) {
		t.Fatal("accepted media")
	}
}

func TestMLX4ExpertSampling(t *testing.T) {
	bank := tailBank{grouped: true}
	model := &Decoder{qwen35: &qwen35Decoder{mlx4Experts: true, prefillRows: 512}, topK: 8, nExperts: 256, blocks: []block{{moeBank: bank}, {moeBank: bank}}}
	d := &batchedMetalDecoder{model: model, paged: &metalPagedKV{}, sampleRowLimit: model.shortPromptSampleRows()}
	if d.sampleRowLimit != 31 {
		t.Fatalf("got %d sampling rows", d.sampleRowLimit)
	}
	for n := 1; n <= 33; n++ {
		want := n >= 8 && n <= 31
		if d.predictPrompt(n, 0, false) != want || d.predictPrompt(n, 31, false) != want || d.predictPrompt(n, 31, true) || d.predictPrompt(n, 0, true) {
			t.Errorf("wrong sampling policy at %d rows", n)
		}
	}
	d.mtp = new(metalBatchMTP)
	if d.predictPrompt(24, 0, false) {
		t.Fatal("accepted MTP")
	}
	d.mtp = nil
	d.control = []buffer{nil}
	if d.predictPrompt(24, 0, false) {
		t.Fatal("accepted control vector")
	}
	model.blocks[1].moeBank = tailBank{}
	if model.shortPromptSampleRows() != 0 {
		t.Fatal("ignored unsupported second bank")
	}
}

type llamaSampleGate struct {
	gpudecode.Weight
	first int
}

func (g llamaSampleGate) LlamaPromptMinRows() int { return g.first }

func TestLlamaPromptSamplingBoundaries(t *testing.T) {
	d := &Decoder{blocks: make([]block, 2)}
	for i := range d.blocks {
		d.blocks[i].wG = quantLinear{w: llamaSampleGate{first: 3}}
	}
	if d.llamaPromptMinRows() != 3 {
		t.Fatal("missing low-bit gate policy")
	}
	d.blocks[1].wG = quantLinear{w: llamaSampleGate{first: 8}}
	if d.llamaPromptMinRows() != 8 {
		t.Fatal("ignored stricter final gate")
	}
	for _, gate := range []quantLinear{{}, {w: llamaSampleGate{}}, {w: llamaSampleGate{first: 8}, float32Projection: true}} {
		d.blocks[1].wG = gate
		if d.llamaPromptMinRows() != 0 {
			t.Fatal("accepted unsupported last gate")
		}
	}
	b := &batchedMetalDecoder{model: d, llamaSampleMin: 8}
	for n := 1; n <= 64; n++ {
		want := n == 8 || n >= 10 && n <= 16 || n >= 18 && n <= 24 || n >= 26 && n <= 31
		if b.predictPrompt(n, 0, false) != want || b.predictPrompt(n, 1, false) || b.predictPrompt(n, 0, true) {
			t.Errorf("wrong Llama sample policy at %d rows", n)
		}
	}
	step := batchIteration{mixed: b}
	r := &scheduledBatchRequest{history: make([]int, 8), promptLen: 8, end: 16, logprobs: -1}
	if !step.canSamplePrefill(r, 64) {
		t.Fatal("skipped fresh greedy prompt")
	}
	r.logprobs = 2
	if !step.canSamplePrefill(r, 64) {
		t.Fatal("skipped fresh scores")
	}
	r.media = []mediaSpan{{}}
	if step.canSamplePrefill(r, 64) {
		t.Fatal("accepted media")
	}
	b.control = []buffer{nil}
	if b.predictPrompt(8, 0, false) {
		t.Fatal("accepted control vector")
	}
}

func TestDensePromptGroupBudget(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 64}}, paged: &metalPagedKV{}, sampleRowLimit: 64}
	step := batchIteration{mixed: d}
	for _, tc := range []struct {
		name                string
		first, last, budget int
		want                bool
	}{
		{"uneven", 8, 15, 23, true}, {"over-budget", 8, 15, 22, false},
		{"below", 16, 15, 64, true}, {"cross", 16, 16, 64, true}, {"cross-one", 16, 17, 64, true},
		{"above", 16, 18, 64, true}, {"full", 32, 32, 64, true}, {"over", 32, 33, 128, false},
		{"reuse", 8, 8, 64, false}, {"partial", 8, 8, 64, false}, {"media", 8, 8, 64, false},
		{"blocked", 8, 8, 64, false}, {"draft", 8, 8, 64, false}, {"scores", 8, 8, 64, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var running []*scheduledBatchRequest
			for _, n := range []int{tc.first, tc.last} {
				running = append(running, &scheduledBatchRequest{promptLen: n, history: make([]int, n), end: n + 1, logprobs: -1, stream: &BatchStream{tokens: make(chan BatchToken, 1)}})
			}
			r := running[1]
			switch tc.name {
			case "reuse":
				r.reusePrompt = true
			case "partial":
				r.pos = 1
			case "media":
				r.media = []mediaSpan{{}}
			case "blocked":
				r.stream.tokens <- BatchToken{}
			case "draft":
				r.drafts = true
			case "scores":
				r.logprobs = 2
			}
			step.build(running, tc.budget, tc.budget, 32, true, true, 128)
			if step.sampleBatch != tc.want {
				t.Fatalf("combined %v, want %v", step.sampleBatch, tc.want)
			}
			for i, r := range step.prefill {
				if (len(step.groups[i])+r.pos == r.promptLen) != tc.want {
					t.Fatalf("invalid group %d length %d", i, len(step.groups[i]))
				}
			}
		})
	}
}

func TestDensePrivateReplayBudget(t *testing.T) {
	d := &batchedMetalDecoder{
		model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 64, taps: 4}},
		paged: &metalPagedKV{}, sampleRowLimit: 64,
	}
	for _, tc := range []struct {
		name string
		rows int
		want bool
	}{
		{"unrelated", 8, true}, {"private", 32, true}, {"shared-page", 33, true},
		{"mixed-reuse", 8, false}, {"waiting", 8, false}, {"leader", 8, false},
		{"queued", 8, false}, {"disabled", 8, false}, {"restored", 8, true},
		{"warm-full", 70, true}, {"warm-over", 71, false}, {"warm-page", 65, true}, {"intermediate", 70, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step := batchIteration{mixed: d, checkpointSpacing: qwenPromptCheckpointTokens,
				prefillWait: make([]bool, 2), prefillEnd: make([]int, 2)}
			var running []*scheduledBatchRequest
			for _, n := range []int{3, tc.rows} {
				running = append(running, &scheduledBatchRequest{
					history: make([]int, n), promptLen: n, end: n + 1, reusePrompt: true,
					logprobs: -1, stream: &BatchStream{tokens: make(chan BatchToken, 1)},
				})
			}
			switch tc.name {
			case "mixed-reuse":
				running[1].reusePrompt = false
			case "waiting":
				step.prefillWait[1] = true
			case "leader":
				step.prefillEnd[0] = 2
			case "queued":
				running[1].queuedPrefix = 4
			case "disabled":
				step.checkpointLimit = -1
			case "restored":
				running[0].pos = 1
			case "intermediate":
				step.checkpointSpacing = 32
				running[1].pos = 9
			case "warm-full", "warm-over", "warm-page":
				running[1].pos = 9
			}
			step.build(running, 64, 64, 32, true, true, 128)
			if step.sampleBatch {
				for i, r := range running {
					if got, want := len(step.groups[i]), r.promptLen-r.pos; got != want {
						t.Fatalf("group %d has %d rows, want %d", i, got, want)
					}
				}
			}
			if step.sampleBatch != tc.want {
				t.Fatalf("combined %v, want %v", step.sampleBatch, tc.want)
			}
		})
	}
}

func TestMLX4ExpertSuffixBudget(t *testing.T) {
	d := &batchedMetalDecoder{
		model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 512, mlx4Experts: true}, nExperts: 256},
		paged: &metalPagedKV{}, sampleRowLimit: 31,
	}
	checkQwenSuffixBudget(t, d, []suffixBudgetCase{
		{"partial-tile", 31, 7, 64, 6},
		{"first-tile", 31, 8, 64, 8},
		{"grouped", 31, 24, 64, 24},
		{"max", 31, 31, 64, 31},
		{"over-limit", 31, 32, 64, 31},
		{"no-spare-row", 31, 8, 7, 7},
		{"next-checkpoint", 500, 24, 64, 12},
		{"after-checkpoint", 512, 24, 64, 24},
		{"preempted", 31, 8, 64, 7},
		{"draft", 31, 8, 64, 7},
		{"media", 31, 8, 64, 7},
	})
}

func TestDenseQwenPromptSuffixBudget(t *testing.T) {
	d := &batchedMetalDecoder{
		model: &Decoder{qwen35: &qwen35Decoder{prefillRows: 64}},
		paged: &metalPagedKV{}, sampleRowLimit: 64,
	}
	checkQwenSuffixBudget(t, d, []suffixBudgetCase{
		{"single", 31, 1, 64, 1},
		{"full-page", 31, 2, 64, 2},
		{"max", 31, 64, 64, 64},
		{"over-limit", 31, 65, 128, 64},
		{"no-spare-row", 31, 8, 7, 7},
		{"next-checkpoint", 500, 32, 64, 12},
		{"after-checkpoint", 512, 20, 64, 20},
		{"preempted", 31, 8, 64, 7},
		{"draft", 31, 8, 64, 7},
		{"media", 31, 8, 64, 7},
	})
}

type suffixBudgetCase struct {
	name                    string
	pos, rows, budget, want int
}

func checkQwenSuffixBudget(t *testing.T, d *batchedMetalDecoder, cases []suffixBudgetCase) {
	t.Helper()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, scores := range []int{-1, 2} {
				n := tc.pos + tc.rows
				r := &scheduledBatchRequest{
					history: make([]int, n), pos: tc.pos, promptLen: n, end: n + 1,
					stream: &BatchStream{tokens: make(chan BatchToken, 1)}, logprobs: scores,
					reusePrompt: true, drafts: tc.name == "draft", preempted: tc.name == "preempted",
				}
				if tc.name == "media" {
					r.media = []mediaSpan{{}}
				}
				step := batchIteration{mixed: d, checkpointSpacing: qwenPromptCheckpointTokens}
				step.build([]*scheduledBatchRequest{r}, tc.budget, tc.budget, 32, true, false, 2048)
				if len(step.seqs) != 1 || len(step.groups[0]) != tc.want {
					t.Fatalf("logprobs %d: groups %v, want %d rows", scores, step.groups, tc.want)
				}
			}
		})
	}
}

func TestDenseShortPromptLayouts(t *testing.T) {
	for _, tc := range []struct{ width, layers, want int }{
		{1024, 24, 64}, {2048, 24, 64}, {2560, 32, 64}, {4096, 32, 64}, {1024, 32, 0}, {2560, 24, 0}, {2048, 32, 0},
	} {
		d := &Decoder{d: tc.width, qwen35: &qwen35Decoder{}, blocks: make([]block, tc.layers)}
		for i := range d.blocks {
			d.blocks[i].wG = quantLinear{w: shortSampleGate{rows: 64}}
		}
		if got := d.shortPromptSampleRows(); got != tc.want {
			t.Fatalf("%dx%d got %d rows, want %d", tc.width, tc.layers, got, tc.want)
		}
		d.blocks[tc.layers-1].wG = quantLinear{w: shortSampleGate{rows: 64}, float32Projection: true}
		if d.shortPromptSampleRows() != 0 {
			t.Fatal("accepted FP32 final gate")
		}
	}
}

func TestMappedQ4KSamplingBoundaries(t *testing.T) {
	b := &batchedMetalDecoder{model: &Decoder{qwen35: &qwen35Decoder{}}, shortPrefillTile: 64, sampleRowLimit: 64}
	for _, n := range []int{32, 33, 34, 48, 49, 50, 64, 65} {
		want := n <= 64 && n != 33 && n != 49
		if b.predictPrompt(n, 0, false) != want || b.predictPrompt(n, 31, false) != want {
			t.Errorf("unexpected policy for %d rows", n)
		}
	}
}

func TestDensePeerScoringLimits(t *testing.T) {
	for _, tc := range []struct {
		name                                string
		width, peers, rows, budget, scratch int
		want                                bool
	}{
		{"full", 4096, 16, 7, 112, 112, true},
		{"extra-peer", 4096, 17, 4, 112, 112, false},
		{"extra-rows", 4096, 16, 8, 128, 128, false},
		{"2B-full", 2048, 16, 16, 256, 256, true},
		{"2B-small", 2048, 8, 16, 256, 256, false},
		{"2B-nine", 2048, 9, 16, 256, 256, true},
		{"2B-long", 2048, 12, 17, 256, 256, false},
		{"2B-mixed", 2048, 16, 12, 256, 256, false},
		{"2B-budget", 2048, 16, 16, 255, 256, false},
		{"2B-scratch", 2048, 16, 16, 256, 255, false},
		{"token-limit", 4096, 16, 7, 111, 112, false},
		{"scratch-limit", 4096, 16, 7, 112, 111, false},
		{"wide-gate", 4096, 12, 4, 112, 112, true},
		{"narrow-gate", 4096, 12, 2, 112, 112, false},
		{"per-request", 4096, 2, 48, 112, 112, true},
		{"single-over", 4096, 2, 10, 112, 112, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &batchedMetalDecoder{model: &Decoder{d: tc.width, qwen35: &qwen35Decoder{prefillRows: tc.scratch}}, paged: &metalPagedKV{}, sampleRowLimit: 64, shortPrefillTile: 64}
			if tc.name == "narrow-gate" {
				d.sampleRowLimit = 32
			}
			if tc.name == "wide-gate" || tc.name == "narrow-gate" {
				d.shortPrefillTile = 0
			}
			step := batchIteration{mixed: d}
			var running []*scheduledBatchRequest
			for i := range tc.peers {
				n := tc.rows
				if tc.name == "2B-mixed" && i == 15 {
					n = 17
				}
				if tc.name == "single-over" && i == 0 {
					n = 65
				}
				running = append(running, &scheduledBatchRequest{promptLen: n, history: make([]int, n), end: n + 1, logprobs: -1, stream: &BatchStream{tokens: make(chan BatchToken, 1)}})
			}
			if got := step.canSampleTogether(running, tc.budget, 128); got != tc.want {
				t.Fatalf("combined %v, want %v", got, tc.want)
			}
		})
	}
}

func TestQwen3SecondPromptTile(t *testing.T) {
	for _, width := range []int{2560, 4096} {
		d := &batchedMetalDecoder{model: &Decoder{d: width}, shortPrefillTile: 64, paged: &metalPagedKV{}}
		for rows := 65; rows <= 129; rows++ {
			want := rows <= 128 && rows%16 != 1
			if d.predictPrompt(rows, 0, false) != want || d.predictPrompt(rows, 1, false) || d.predictPrompt(rows, 0, true) {
				t.Fatalf("unexpected sampling policy at width %d, rows %d", width, rows)
			}
		}
		d.paged.layout.q8 = true
		if d.predictPrompt(128, 0, false) {
			t.Fatal("enabled second tile for quantized KV")
		}
	}
}

func TestQwen3MixedPromptRows(t *testing.T) {
	for _, width := range []int{2560, 4096} {
		d := &batchedMetalDecoder{model: &Decoder{d: width}, paged: &metalPagedKV{}, shortPrefillTile: 64}
		for _, tc := range []struct{ active, limit, pending, want int }{
			{0, 32, 113, 32}, {1, 32, 113, 31}, {2, 32, 113, 30}, {3, 32, 113, 29}, {4, 32, 113, 28}, {5, 32, 113, 32},
			{4, 32, 28, 28}, {4, 32, 29, 32}, {4, 32, 32, 32}, {4, 32, 33, 28},
			{2, 31, 513, 31}, {2, 33, 513, 33}, {2, 64, 513, 64}, {2, 128, 513, 128},
		} {
			if got := d.mixedPromptRows(tc.active, tc.limit, tc.pending); got != tc.want {
				t.Errorf("width %d %+v got %d", width, tc, got)
			}
		}
		d.paged.layout.q8 = true
		if got := d.mixedPromptRows(1, 32, 513); got != 32 {
			t.Errorf("changed Q8 KV to %d", got)
		}
	}
}

func TestMappedDensePromptSampling(t *testing.T) {
	d := &batchedMetalDecoder{model: &Decoder{}, denseSampleRows: 64}
	for _, pos := range []int{0, 37, 128} {
		for _, rows := range []int{1, 2, 3, 8, 33, 49, 64, 65, 128} {
			want := rows >= 3 && rows <= 64
			if d.predictPrompt(rows, pos, false) != want || d.predictPrompt(rows, pos, true) {
				t.Errorf("position %d, rows %d: unexpected scoring policy", pos, rows)
			}
		}
	}
	for _, tc := range []struct {
		name                 string
		cached, budget, want int
		media, control       bool
	}{
		{"complete", 37, 8, 8, false, false},
		{"remainder", 0, 8, 7, false, false},
		{"budget", 37, 7, 7, false, false},
		{"media", 37, 8, 7, true, false},
		{"control", 37, 8, 7, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &scheduledBatchRequest{history: make([]int, 45), pos: 37, promptLen: 45, end: 49, logprobs: 0,
				reusePrompt: true, stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
			r.stream.cached.Store(int64(tc.cached))
			if tc.media {
				r.media = []mediaSpan{{}}
			}
			if tc.control {
				d.control = []buffer{nil}
				defer func() { d.control = nil }()
			}
			step := batchIteration{mixed: d}
			step.build([]*scheduledBatchRequest{r}, tc.budget, 8, 8, true, false, 128)
			if got := len(step.groups[0]); got != tc.want {
				t.Fatalf("built %d rows, want %d", got, tc.want)
			}
		})
	}
}
