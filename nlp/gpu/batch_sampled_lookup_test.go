package gpu

import (
	"io"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// lookupRequest builds a fresh request, since samplers carry state.
type lookupRequest struct {
	name  string
	draws bool // depends on the random stream
	make  func(seed uint64) BatchRequest
}

func sampledLookupRequests(t *testing.T, vocab int) []lookupRequest {
	t.Helper()
	words := make([]string, vocab)
	for i := range words {
		words[i] = string(rune('a' + i%26))
	}
	sample := func(change func(*nlp.Sampler)) func(uint64) BatchRequest {
		return func(seed uint64) BatchRequest {
			s := nlp.NewSampler(seed)
			s.Temperature = 0.2
			change(s)
			return BatchRequest{Sampler: s}
		}
	}
	guided := func(base func(uint64) nlp.TokenSampler) func(uint64) BatchRequest {
		return func(seed uint64) BatchRequest {
			guide, err := nlp.NewGrammarGuide(`root ::= [a-m]*`, words)
			if err != nil {
				t.Fatal(err)
			}
			return BatchRequest{Sampler: guide.Sampler(base(seed), vocab-1)}
		}
	}
	return []lookupRequest{
		{"server defaults", true, sample(func(s *nlp.Sampler) { s.TopK, s.TopP, s.MinP, s.TemperatureLast = 40, 0.95, 0.05, true })},
		{"temperature only", true, sample(func(s *nlp.Sampler) {})},
		{"top-p", true, sample(func(s *nlp.Sampler) { s.TopP = 0.9 })},
		{"penalties", true, sample(func(s *nlp.Sampler) { s.TopK, s.RepeatPenalty, s.FreqPenalty, s.PenaltyLastN = 20, 1.02, 0.01, 48 })},
		{"penalties without top-k", true, sample(func(s *nlp.Sampler) { s.PresencePenalty = 0.05 })},
		{"greedy with penalty", false, sample(func(s *nlp.Sampler) { s.Temperature, s.RepeatPenalty = 0, 1.02 })},
		{"host sampler", true, sample(func(s *nlp.Sampler) { s.DRYMultiplier, s.DRYAllowedLen = 0.01, 12 })},
		{"bias", false, func(uint64) BatchRequest {
			return BatchRequest{LogitBias: map[int]float32{3: 0.05, 5: float32(math.Inf(-1))}}
		}},
		{"penalty and bias", false, func(seed uint64) BatchRequest {
			req := sample(func(s *nlp.Sampler) { s.Temperature, s.TopK, s.RepeatPenalty = 0, 20, 1.02 })(seed)
			req.LogitBias = map[int]float32{3: 0.05, 5: float32(math.Inf(-1))}
			return req
		}},
		{"grammar", false, guided(func(uint64) nlp.TokenSampler { return nlp.Greedy() })},
		{"grammar and bias", false, func(seed uint64) BatchRequest {
			req := guided(func(uint64) nlp.TokenSampler { return nlp.Greedy() })(seed)
			req.LogitBias = map[int]float32{0: 0.5, 1: 0.5, 2: float32(math.Inf(-1)), 6: 9}
			return req
		}},
		{"sampled grammar", true, guided(func(seed uint64) nlp.TokenSampler {
			s := nlp.NewSampler(seed)
			s.Temperature = 0.2
			return s
		})},
	}
}

// noisyDecoder favors the next token ID. Its logits depend on the last token
// and the position alone, so windows and single steps agree exactly.
type noisyDecoder struct {
	schedulerTestDecoder
	windows int
}

const noisyVocab = 26

type hostLogits struct {
	values []float32
}

func (l *hostLogits) Rows() int                       { return len(l.values) / noisyVocab }
func (l *hostLogits) Cols() int                       { return noisyVocab }
func (l *hostLogits) DownloadF32(dst []float32) error { copy(dst, l.values); return nil }
func (l *hostLogits) ToHost() (*tensor.Tensor, error) { panic("unused") }
func (l *hostLogits) Free()                           {}
func (l *hostLogits) add(token, pos int) *hostLogits {
	for id := range noisyVocab {
		v := float32((token*31+pos*17+id*id*7)%23) / 23
		if id == (token+1)%10 {
			v += 1.2
		}
		l.values = append(l.values, v)
	}
	return l
}

func (*noisyDecoder) Ctx() int             { return 128 }
func (*noisyDecoder) supportsLookup() bool { return true }
func (*noisyDecoder) verifyLookup(gpudecode.BatchSequence, []int) ([]int, error) {
	panic("a sampled request was verified greedily")
}
func (*noisyDecoder) verifyLookupBatch([]gpudecode.BatchSequence, [][]int) ([][]int, error) {
	panic("a sampled request was verified greedily")
}

func (d *noisyDecoder) Logits(active []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	out := &hostLogits{}
	for i, seq := range active {
		s := seq.(*schedulerTestSequence)
		out.add(int(tokens[i]), s.pos)
		s.pos++
	}
	return out, nil
}

func (d *noisyDecoder) verifySampledBatch(active []gpudecode.BatchSequence, windows [][]int, pick lookupPicker) ([][]int, error) {
	d.windows++
	out := make([][]int, len(windows))
	for i, window := range windows {
		s := active[i].(*schedulerTestSequence)
		for row, token := range window {
			next, err := pick.pickToken(i, out[i], new(hostLogits).add(token, s.pos))
			if err != nil {
				return nil, err
			}
			s.pos++
			out[i] = append(out[i], next)
			if row+1 < len(window) && window[row+1] != next {
				break
			}
		}
	}
	return out, nil
}

// With equal logits, a request receives the same tokens with and without
// drafts, whatever its sampler.
func TestSampledLookupKeepsTokens(t *testing.T) {
	for _, slots := range []int{1, 3} {
		for _, kind := range sampledLookupRequests(t, noisyVocab) {
			proposed, accepted, windows := 0, 0, 0
			run := func(disable bool, seed uint64) (out [][]int) {
				dec := &noisyDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: slots}}
				sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativePromptLookup})
				if err != nil {
					t.Fatal(err)
				}
				defer sch.Close()
				streams := make([]*BatchStream, slots)
				for i := range streams {
					req := kind.make(seed + uint64(i))
					for j := range 32 {
						req.Prompt = append(req.Prompt, (i+j)%10)
					}
					req.MaxNew, req.DisableSpeculation = 60, disable
					// The copied text can contain the end token.
					req.Prompt[7] = noisyVocab - 1
					req.Options = []nlp.GenerateOption{nlp.WithEOS(noisyVocab - 1)}
					if streams[i], err = sch.Submit(t.Context(), req); err != nil {
						t.Fatal(err)
					}
				}
				for _, stream := range streams {
					var tokens []int
					for {
						token, err := stream.Next(t.Context())
						if err == io.EOF {
							break
						}
						if err != nil {
							t.Fatal(err)
						}
						tokens = append(tokens, token)
					}
					out = append(out, tokens)
					stats := stream.SpeculationStats()
					proposed, accepted = proposed+stats.Proposed, accepted+stats.Accepted
				}
				sch.Close()
				windows += dec.windows
				return out
			}
			for seed := range uint64(5) {
				want := run(true, 100*seed)
				if seed == 0 && windows != 0 {
					t.Fatalf("%s: drafts without speculation", kind.name)
				}
				if got := run(false, 100*seed); !slices.EqualFunc(got, want, slices.Equal[[]int]) {
					t.Errorf("%s, %d slots, seed %d: %v, want %v", kind.name, slots, seed, got, want)
				}
			}
			if accepted == 0 || windows == 0 {
				t.Errorf("%s, %d slots: accepted %d of %d drafts in %d windows", kind.name, slots, accepted, proposed, windows)
			}
		}
	}
}

// Requests that must report log probabilities decode without drafts.
func TestSampledLookupLeavesLogprobsAlone(t *testing.T) {
	dec := &noisyDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 2}}
	sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativePromptLookup})
	if err != nil {
		t.Fatal(err)
	}
	defer sch.Close()
	count := 1
	prompt := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5}
	stream, err := sch.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: 20, Logprobs: &count})
	if err != nil {
		t.Fatal(err)
	}
	for {
		token, err := stream.NextToken(t.Context())
		if err == io.EOF {
			break
		}
		if err != nil || len(token.Logprobs) != 2 {
			t.Fatal(token, err)
		}
	}
	if stats := stream.SpeculationStats(); stats.Proposed != 0 {
		t.Fatalf("proposed %d drafts", stats.Proposed)
	}
}

type countingSampler struct {
	nlp.TokenSampler
	calls int
}

func (s *countingSampler) SampleWithHistory(logits []float64, history []int) int {
	s.calls++
	return s.TokenSampler.SampleWithHistory(logits, history)
}

// A window that contains the end of a request neither draws past it nor calls
// the token callback twice.
func TestSampledLookupStopsAtEnd(t *testing.T) {
	dec := &noisyDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 1}}
	sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativePromptLookup})
	if err != nil {
		t.Fatal(err)
	}
	defer sch.Close()
	base := nlp.NewSampler(1)
	base.Temperature = 0.01
	sampler := &countingSampler{TokenSampler: base}
	callbacks := 0
	req := BatchRequest{Sampler: sampler, MaxNew: 40, Options: []nlp.GenerateOption{
		nlp.WithTokenCallback(func(token int) bool { callbacks++; return callbacks > 12 && token == 4 }),
	}}
	for i := range 34 {
		req.Prompt = append(req.Prompt, i%10)
	}
	stream, err := sch.Submit(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	tokens := 0
	for {
		if _, err := stream.Next(t.Context()); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		tokens++
	}
	if dec.windows == 0 || callbacks != tokens {
		t.Errorf("%d callbacks for %d tokens, %d windows", callbacks, tokens, dec.windows)
	}

	// An end token is known before the callback runs.
	sampler.calls = 0
	req.Options = []nlp.GenerateOption{nlp.WithEOS(9)}
	dec.windows = 0
	if stream, err = sch.Submit(t.Context(), req); err != nil {
		t.Fatal(err)
	}
	tokens = 0
	for {
		if _, err := stream.Next(t.Context()); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		tokens++
	}
	if dec.windows == 0 || sampler.calls != tokens {
		t.Errorf("%d draws for %d tokens, %d windows", sampler.calls, tokens, dec.windows)
	}
}

// Sampled tokens outside a window confirm or refute the draft that the gate
// follows.
func TestSampledStepFeedsLookupGate(t *testing.T) {
	dec := &noisyDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 1}}
	seq := dec.NewSequence()
	sampler := nlp.NewSampler(1)
	sampler.Temperature = 0.01
	r := &scheduledBatchRequest{
		ctx: t.Context(), seq: seq, history: []int{1, 2, 3}, pos: 2, promptLen: 3, end: 20, logprobs: -1, sampler: sampler,
		lookup: &promptLookupGate{shadow: []int{4, 5}}, stream: &BatchStream{tokens: make(chan BatchToken, 4)},
	}
	b := batchIteration{tokenBudget: 8, seqs: []gpudecode.BatchSequence{seq}, tokens: []int32{3}, ready: []*scheduledBatchRequest{r}}
	if err := b.decodePlain(dec, 1, time.Now().Add(-time.Millisecond), true); err != nil {
		t.Fatal(err)
	}
	if r.lookup.confirmed != 1 || r.lookup.ordinary <= 0 || !slices.Equal(r.history, []int{1, 2, 3, 4}) {
		t.Fatalf("history %v, gate %+v", r.history, r.lookup)
	}
}

// A decoder without a prefiller reads prompts token by token. Drafts of
// another request must not make such a row emit early.
func TestLookupWaitsForPromptRows(t *testing.T) {
	dec := &groupedLookupTestDecoder{lookupTestDecoder: lookupTestDecoder{schedulerTestDecoder{slots: 2}}}
	b := batchIteration{tokenBudget: 16}
	repeat := []int{1, 2, 3, 4, 5, 6, 7, 1, 2, 3}
	for i, r := range []*scheduledBatchRequest{
		{history: repeat, pos: len(repeat) - 1, promptLen: 7},
		{history: []int{20, 30, 40}, promptLen: 3},
	} {
		seq := dec.NewSequence().(*schedulerTestSequence)
		seq.pos = r.pos
		r.ctx, r.seq, r.end, r.logprobs, r.lookup = t.Context(), seq, 24, -1, new(promptLookupGate)
		r.stream = &BatchStream{tokens: make(chan BatchToken, servingDraftTokens+1)}
		b.ready, b.seqs = append(b.ready, r), append(b.seqs, seq)
		b.tokens = append(b.tokens, int32(r.history[r.pos]))
		b.groups = append(b.groups, b.tokens[i:i+1])
	}
	if err := b.execute(dec, nil, false, SpeculativePromptLookup); err != nil {
		t.Fatal(err)
	}
	if r := b.ready[1]; r.pos != 1 || len(r.history) != 3 || len(r.stream.tokens) != 0 {
		t.Fatalf("the prompt row is at %d with history %v", r.pos, r.history)
	}
	if len(b.ready[0].stream.tokens) != 1 {
		t.Fatalf("the other row emitted %d tokens", len(b.ready[0].stream.tokens))
	}
}
