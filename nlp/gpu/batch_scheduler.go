package gpu

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
)

const defaultMixedPromptRows = 32

// BatchSchedulerConfig sets the token budget and admission limits of a scheduler.
type BatchSchedulerConfig struct {
	// TokenBudget limits total decode and prefill rows per iteration. Zero uses 512.
	TokenBudget int
	// PrefillBatch limits prompt-only iterations. Zero uses TokenBudget.
	PrefillBatch int
	// PreferPrefillThroughput lets an idle Metal scheduler collect up to
	// two passes of short dense Qwen3.5 MLX4 prompts. This can delay the
	// first response while reducing the time to serve the whole burst.
	// Each pass still respects PrefillBatch and TokenBudget.
	PreferPrefillThroughput bool
	// PreferFirstResponse lets a short cold request start ahead of a
	// dense Qwen3.5 MLX4 or Q4_K burst. This can delay the other responses.
	// PreferPrefillThroughput takes precedence if both options are set.
	PreferFirstResponse bool
	// SoloPrefillBatch optionally lowers the prompt chunk size when only
	// one request is running. Zero keeps PrefillBatch. MergedPrefill may
	// still group several chunks while preserving their projection widths.
	SoloPrefillBatch int
	// DisableContinuousBatching defers prompt rows while any stream can
	// decode a generated token. The default allows mixed prompt and decode steps.
	DisableContinuousBatching bool
	// PrefillChunk limits prompt rows while decode is active. Zero uses 32.
	PrefillChunk int
	// MergedPrefill lets a lone prompt run several chunks of
	// PrefillBatch rows in one pass, up to this many rows, so that each
	// expert's weights are read once for all of them. It applies to Qwen3.5
	// MoE models on Metal with paged KV and does not change their output.
	// PrefillBatch must select each expert eight times on average, which
	// takes 256 rows with 8 of 256 experts per token. On M2 Pro the last
	// chunk may be shorter when it already uses grouped MLX4 products.
	// Such a pass can exceed TokenBudget, and a request that arrives
	// meanwhile waits for its end, so the scheduler returns to single chunks
	// for a minute after requests ran side by side. Zero disables it.
	MergedPrefill int
	// MaxWaiting limits new submissions to the waiting queue. Zero uses 64.
	// A retry after KV exhaustion can temporarily exceed the limit.
	MaxWaiting int
	// ReusePrompt enables prefix reuse by default for supporting decoders.
	// BatchRequest.CachePrompt overrides it.
	ReusePrompt bool
	// CheckpointInterval sets the spacing of periodic recurrent prompt
	// snapshots in tokens, rounded up to whole 32-token pages. Zero uses
	// 512. The last full page and shared branches can be saved separately.
	CheckpointInterval int
	// MaxCheckpoints limits saved recurrent prompt snapshots per slot.
	// Zero uses only the decoder's shared memory budget. -1 disables
	// prompt snapshots without affecting context shifts or live forks.
	MaxCheckpoints int
	// PromptCacheBytes caps idle shared Metal KV pages and saved recurrent
	// snapshots. Positive limits exclude KV permanently reserved by fixed
	// slots. Zero uses the decoder's limits. -1 drops all idle prefixes.
	PromptCacheBytes int64
	// CacheIdleSlots controls when paged Metal slots count against a positive
	// prompt budget. Nil counts them on release. True waits until the next
	// admission selects a slot. False charges only detached pages and extra
	// snapshots. The KV pool can always reclaim idle slots under pressure.
	CacheIdleSlots *bool
	// Speculative controls prompt lookup on supporting decoders. Metal verifies
	// drafts with the request's own sampler, grammar and biases, which run once
	// per emitted token as in ordinary decoding. Several rows evaluated together
	// round differently from one row, so a fixed seed repeats the tokens of
	// ordinary decoding only while that does not change a draw. Requests for log
	// probabilities decode without drafts, and MTP and draft models serve greedy
	// requests only.
	Speculative SpeculativeMode
	// LookupLimit pauses adaptive lookup at this many active requests. Zero uses 16.
	LookupLimit int
	// Ngram selects fixed-length matching for SpeculativePromptLookup.
	Ngram NgramLookup
	// Draft is the draft model of SpeculativeDraft. Drafts are verified for
	// a lone greedy request; concurrent requests decode one token per step.
	Draft *DraftModel
	// TargetStep is the average step time that decoding streams should see
	// while other prompts are read. When a load exceeds it for longer than a
	// short burst, every second step skips the prompts until the average
	// recovers. Zero lets every step read prompt rows.
	TargetStep time.Duration
	// Admit checks a queued candidate before reserving a decoder slot.
	// Returning false leaves the queue in order. A lone request bypasses this
	// hook. Idle multi-slot Metal decoders with compact MLA or resident
	// MLX4 experts may collect peers for 500 µs from the first submission.
	Admit func(AdmissionState) bool
	// ObserveDecode receives ordinary decode times including token selection
	// and excluding prompt work. It runs on the scheduler goroutine outside
	// the queue lock.
	ObserveDecode func(DecodeTiming)
	// Preempt asks the scheduler to return one running sequence to the queue when
	// no decoder slot is available. The next admission recomputes its cached
	// prefix. A nil policy preserves the running sequences.
	Preempt func(BatchMetrics) bool
	// KeepWarm lets a Metal decoder keep its weights mapped between requests,
	// because macOS drops the mappings of an idle model and the next request
	// then starts late. The scheduler calls it about twice a second with the
	// time since the last step. While it returns true, the GPU reads one byte of
	// every weight. After false the scheduler waits for the next request.
	// It runs on the scheduler goroutine and must not block.
	KeepWarm func(idle time.Duration) bool
}

// AdmissionState is the scheduler's snapshot for an admission decision.
type AdmissionState struct {
	// Running is the number of sequences that already hold decoder slots.
	Running int
	// KVTokens counts live tokens and pending prompt positions in those sequences.
	KVTokens int
	// ShortestKV is the smallest live or pending context among the running sequences.
	ShortestKV int
	// CandidatePrompt is the number of tokens the queued candidate will need.
	CandidatePrompt int
	// StepEWMA is the smoothed duration of completed decode iterations.
	StepEWMA time.Duration
}

// BatchMetrics is a snapshot of admission, generated tokens and logical KV use.
type BatchMetrics struct {
	// Waiting is the number of requests queued for admission.
	Waiting int
	// Running is the number of requests with active decoder sequences.
	Running int
	// KVTokens counts cached positions across the active sequences.
	KVTokens int
	// PrefillTokens counts prompt rows before the row used to sample the first token.
	PrefillTokens uint64
	// PrefillTokensReused counts prompt work skipped through cached prefixes.
	PrefillTokensReused uint64
	// PrefixCacheHits counts successful idle-slot and concurrent prefix reuse.
	PrefixCacheHits uint64
	// MTPPauses counts requests that [SpeculativeMTP] continued with ordinary
	// decoding because drafting for them measured slower.
	MTPPauses uint64
	// Experts counts the reads of [WithMetalExpertStream].
	Experts gpudecode.ExpertStreamStats
	// NGramReads counts the rows of Qwen4's n-gram table read from the checkpoint.
	NGramReads nlp.Qwen4RowReads
	// Generated is the total number of tokens emitted by the scheduler.
	Generated uint64
	// LastTTFT is the latest elapsed time from admission request to first token.
	LastTTFT time.Duration
	// LastITL is the latest elapsed time between tokens of a single request.
	LastITL time.Duration
}

// BatchToken is one generated token and its optional scores.
type BatchToken struct {
	// ID is the sampled token.
	ID int
	// Logprobs starts with the sampled token followed by the requested
	// top candidates in descending probability order. A candidate may
	// repeat ID. Probabilities normalize the logits over allowed tokens.
	Logprobs []TokenLogprob
}

// TokenLogprob holds one token ID and its natural log probability.
type TokenLogprob struct {
	// ID identifies the token in the model vocabulary.
	ID int
	// Logprob is the natural logarithm of its normalized probability.
	Logprob float32
}

// BatchStream is a single-consumer stream of generated tokens.
type BatchStream struct {
	tokens             chan BatchToken
	wake               func()
	err                error // published by closing tokens
	cached             atomic.Int64
	proposed, accepted atomic.Int64
	shifts             atomic.Int64
	prompt             int
}

// PromptTokens returns the length of the prompt including its media rows.
func (s *BatchStream) PromptTokens() int { return s.prompt }

// ContextShifts returns how often the request's context was shifted
// (BatchRequest.ContextShift).
func (s *BatchStream) ContextShifts() int { return int(s.shifts.Load()) }

// CachedPromptTokens returns the number of input tokens reused at admission.
// The count is available once the stream has delivered its first token.
func (s *BatchStream) CachedPromptTokens() int { return int(s.cached.Load()) }

// SpeculationStats returns the proposed and accepted draft token counts.
func (s *BatchStream) SpeculationStats() nlp.SpecStats {
	return nlp.SpecStats{Proposed: int(s.proposed.Load()), Accepted: int(s.accepted.Load())}
}

// Next waits for a token, the request's terminal error, or io.EOF after success.
// Its context cancels the read. The Submit context controls the request.
func (s *BatchStream) Next(ctx context.Context) (int, error) {
	token, err := s.NextToken(ctx)
	return token.ID, err
}

// NextToken waits for the next token and its requested scores.
// Its context cancels the read. The Submit context controls the request.
func (s *BatchStream) NextToken(ctx context.Context) (BatchToken, error) {
	select {
	case token, ok := <-s.tokens:
		if ok {
			s.wake()
			return token, nil
		}
		if s.err != nil {
			return BatchToken{}, s.err
		}
		return BatchToken{}, io.EOF
	case <-ctx.Done():
		return BatchToken{}, ctx.Err()
	}
}

// BatchScheduler owns a batched decoder and admits requests between iterations.
// Close releases the decoder. Clients may call Submit and Metrics concurrently.
type BatchScheduler struct {
	dec      gpudecode.BatchedLlama
	borrowed bool
	ctxSize  int
	cfg      BatchSchedulerConfig
	lookup   bool
	sampled  bool // lookup verifies requests that do not decode greedily
	ahead    bool // the decoder can submit a step before its input is known
	mtpSlots int
	draft    *DraftModel
	wake     chan struct{}
	stop     chan struct{}
	done     chan struct{}

	mu           sync.Mutex
	closed       bool
	waiting      []*scheduledBatchRequest
	checkWaiting bool
	background   *scheduledBatchRequest // the next [BatchScheduler.Prefill]

	metrics BatchMetrics

	backgroundRows int  // prompt rows per background step, set by the run loop
	sawShortPrompt bool // the current busy period admitted a short text prompt
}

type scheduledBatchRequest struct {
	resident            *metalBatchLogits // borrowed until the next sampling pass
	ctx                 context.Context
	stopWake            func() bool
	stream              *BatchStream
	control             generation.Config
	sampler             nlp.TokenSampler
	history             []int
	media               []mediaSpan
	text                []int // history without media rows, see samplingHistory
	mediaRows           int
	end, pos, promptLen int
	deferredTokens      int // requested output beyond the current context window
	seq                 gpudecode.BatchSequence
	submitted           time.Time
	lastToken           time.Time
	preempted           bool
	queuedPrefix        int  // branch point for the current queue head, or zero
	sharedPrefix        int  // BatchRequest.SharedPrefix
	prefixPlanned       bool // compared with running prompts as queue head
	promptRemembered    bool
	reusePrompt         bool
	lookup              *promptLookupGate
	lookupText          []int // BatchRequest.LookupText
	ngram               NgramLookup
	mtp                 bool
	mtpAccepted         mtpAcceptance
	logprobs            int
	logitBias           map[int]float32
	lora                []float32
	shift               *ContextShift           // nil ends the request at the context
	drafts              bool                    // eligible for draft-model speculation
	draftSeq            gpudecode.BatchSequence // the request's sequence in the draft model
	draftLen            int                     // tokens of history in draftSeq

	priority, expectedReply int
	bypasses                int
	queuedAtWork            uint64 // evaluated prompt rows and output tokens at enqueue
	shortGroup              bool   // prefix completed in the first of two cold passes
	burstLeader             bool   // first cold request under PreferFirstResponse
	waitedForAdmission      bool   // observed contention on a decoder without a slot count
	background              bool   // evaluates its prompt while the scheduler is idle
}

var (
	// ErrBatchSchedulerClosed reports a submission to a stopped scheduler.
	ErrBatchSchedulerClosed = errors.New("nlp/gpu: batch scheduler is closed")
	// ErrBatchQueueFull reports a request rejected by the waiting queue limit.
	ErrBatchQueueFull = errors.New("nlp/gpu: batch scheduler queue is full")
)

// NewBatchScheduler starts a continuous batch scheduler with exclusive ownership
// of dec. An error leaves dec with the caller.
func NewBatchScheduler(dec gpudecode.BatchedLlama, cfg BatchSchedulerConfig) (*BatchScheduler, error) {
	s, err := newBatchScheduler(dec, cfg)
	if err != nil {
		return nil, err
	}
	go s.run()
	return s, nil
}

func newBatchScheduler(dec gpudecode.BatchedLlama, cfg BatchSchedulerConfig) (*BatchScheduler, error) {
	if dec == nil || cfg.TokenBudget < 0 || cfg.PrefillBatch < 0 || cfg.SoloPrefillBatch < 0 ||
		cfg.PrefillChunk < 0 || cfg.MergedPrefill < 0 || cfg.TargetStep < 0 || cfg.MaxWaiting < 0 || cfg.LookupLimit < 0 {
		return nil, fmt.Errorf("nlp/gpu: invalid batch scheduler configuration")
	}
	if n := cfg.Ngram; n != (NgramLookup{}) && (cfg.Speculative != SpeculativePromptLookup || !n.valid()) {
		return nil, fmt.Errorf("nlp/gpu: invalid fixed n-gram lookup configuration")
	}
	if cfg.PromptCacheBytes < -1 {
		return nil, fmt.Errorf("nlp/gpu: invalid prompt cache size")
	}
	if cfg.MaxCheckpoints < -1 {
		return nil, fmt.Errorf("nlp/gpu: invalid checkpoint limit")
	}
	if cfg.CacheIdleSlots != nil {
		cfg.CacheIdleSlots = new(*cfg.CacheIdleSlots)
	}
	if cfg.PromptCacheBytes == -1 {
		cfg.MaxCheckpoints = -1
	}
	if cfg.CheckpointInterval < 0 || cfg.CheckpointInterval > math.MaxInt-(sharedPromptBlock-1) {
		return nil, fmt.Errorf("nlp/gpu: invalid checkpoint interval")
	}
	if cfg.CheckpointInterval == 0 {
		cfg.CheckpointInterval = qwenPromptCheckpointTokens
	}
	cfg.CheckpointInterval = (cfg.CheckpointInterval + sharedPromptBlock - 1) / sharedPromptBlock * sharedPromptBlock
	if cfg.TokenBudget == 0 {
		cfg.TokenBudget = 512
	}
	if cfg.PrefillBatch == 0 {
		cfg.PrefillBatch = cfg.TokenBudget
	}
	if cfg.PrefillChunk == 0 {
		cfg.PrefillChunk = defaultMixedPromptRows
	}
	if cfg.MaxWaiting == 0 {
		cfg.MaxWaiting = 64
	}
	if cfg.LookupLimit == 0 {
		cfg.LookupLimit = batchedLookupSaturation
	}
	switch cfg.Speculative {
	case "", SpeculativeOff, SpeculativeAuto, SpeculativePromptLookup, SpeculativeMTP, SpeculativeDraft:
	default:
		return nil, fmt.Errorf("nlp/gpu: unknown speculative mode %q", cfg.Speculative)
	}
	spec, supported := dec.(lookupBatchDecoder)
	n := dec.Ctx()
	if n <= 0 {
		return nil, fmt.Errorf("nlp/gpu: batch scheduler decoder has no context capacity")
	}
	var draft *DraftModel
	if cfg.Speculative == SpeculativeDraft {
		if cfg.Draft == nil {
			return nil, fmt.Errorf("nlp/gpu: speculative draft mode needs a draft model")
		}
		copied := *cfg.Draft
		if err := copied.validate(dec); err != nil {
			return nil, err
		}
		draft = &copied
	}
	mtpSlots := 0
	if cfg.Speculative == SpeculativeMTP {
		draft, ok := dec.(mtpBatchDecoder)
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: MTP requires a batched Qwen3.5 Metal decoder")
		}
		if err := draft.enableMTP(); err != nil {
			return nil, err
		}
		mtpSlots = draft.mtpSlots()
	}
	_, sampled := dec.(sampledLookupDecoder)
	s := &BatchScheduler{
		sampled: sampled, dec: dec, ctxSize: n, cfg: cfg, wake: make(chan struct{}, 1),
		lookup:   supported && (cfg.Speculative == SpeculativeAuto || cfg.Speculative == SpeculativePromptLookup) && spec.supportsLookup(),
		mtpSlots: mtpSlots, draft: draft, ahead: runsAhead(dec),
		stop: make(chan struct{}), done: make(chan struct{}),
	}
	return s, nil
}

// Submit queues a request in arrival order. A full queue returns an error.
// The caller owns sampler state and must use one sampler per concurrent request.
// The token callback, if provided, runs on the scheduler goroutine.
func (s *BatchScheduler) Submit(ctx context.Context, req BatchRequest) (*BatchStream, error) {
	return s.submit(ctx, req, false)
}

func (s *BatchScheduler) submit(ctx context.Context, req BatchRequest, background bool) (*BatchStream, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if req.ExpectedOutputTokens < 0 {
		return nil, fmt.Errorf("nlp/gpu: expected output tokens must be nonnegative")
	}
	n := len(req.Prompt)
	if n == 0 || n > s.ctxSize {
		return nil, fmt.Errorf("nlp/gpu: batch prompt length %d outside [1,%d]", n, s.ctxSize)
	}
	for _, token := range req.Prompt {
		if token < 0 || token > math.MaxInt32 {
			return nil, fmt.Errorf("nlp/gpu: invalid batch prompt token %d", token)
		}
	}
	var media []mediaSpan
	if len(req.Media) != 0 {
		if req.ContextShift != nil {
			return nil, fmt.Errorf("nlp/gpu: a request with media cannot shift its context")
		}
		var err error
		if req.Prompt, media, err = expandMedia(s.dec, req.Prompt, req.Media, s.ctxSize); err != nil {
			return nil, err
		}
		n = len(req.Prompt)
		req.SharedPrefix = min(req.SharedPrefix, media[0].start)
	}
	if err := validateBatchLogitBias(req.LogitBias); err != nil {
		return nil, err
	}
	if err := checkBatchLoRA(s.dec, req.LoRA); err != nil {
		return nil, err
	}
	logprobs := -1
	if req.Logprobs != nil {
		logprobs = *req.Logprobs
		if logprobs < 0 || logprobs > 20 {
			return nil, fmt.Errorf("nlp/gpu: invalid top-logprobs count %d", logprobs)
		}
	}
	control := generation.Resolve(req.Options)
	capacity := 1
	speculate := !req.DisableSpeculation && len(media) == 0 && req.Logprobs == nil
	eligible := speculate && len(req.LogitBias) == 0 && (req.Sampler == nil || fastGreedySampler(req.Sampler))
	lookup := s.lookup && (eligible || speculate && s.sampled)
	mtp := s.mtpSlots > 0 && eligible && min(req.MaxNew, s.ctxSize-n) > 1
	drafts := s.draft != nil && eligible
	var lookupText []int
	if lookup && req.LookupText != nil && s.cfg.Ngram.Size == 0 {
		lookupText = req.LookupText()
	}
	if lookup || drafts {
		capacity = servingDraftTokens + 1
		if lookup && s.cfg.Ngram.Draft > servingDraftTokens {
			// Reserve room for the sampled token after an accepted draft.
			capacity = min(batchedLookupRows, s.cfg.Ngram.Draft+1)
		}
	} else if mtp {
		// One cycle and the token after it, while the reader catches up.
		capacity = 2 * (maxMTPDepth + 1)
	}
	if s.ahead {
		capacity = max(capacity, 2) // a submitted step needs room for its token
	}
	t := &BatchStream{tokens: make(chan BatchToken, capacity), wake: s.signal, prompt: n}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, ErrBatchSchedulerClosed
	}
	count := min(req.MaxNew, s.ctxSize-n)
	var shift *ContextShift
	deferredTokens := 0
	if req.ContextShift != nil {
		if s.ctxSize < 4 || req.ContextShift.Keep < 0 || req.ContextShift.Discard < 0 {
			return nil, fmt.Errorf("nlp/gpu: invalid context shift %+v", *req.ContextShift)
		}
		// All speculative paths use end to bound their verification window.
		// Expose additional output only after a shift makes room for it.
		shift, deferredTokens = new(*req.ContextShift), req.MaxNew-count
	}
	if count <= 0 && deferredTokens == 0 {
		close(t.tokens)
		return t, nil
	}
	if !background && len(s.waiting) >= s.cfg.MaxWaiting {
		return nil, ErrBatchQueueFull
	}

	history := slices.Clone(req.Prompt)
	reusePrompt := s.cfg.ReusePrompt
	if req.CachePrompt != nil {
		reusePrompt = *req.CachePrompt
	}
	st := &scheduledBatchRequest{
		ctx: ctx, stopWake: context.AfterFunc(ctx, s.requestCanceled), stream: t, media: media,
		sampler: req.Sampler, control: control, history: history,
		priority: req.Priority, expectedReply: req.ExpectedOutputTokens,
		end: n + count, deferredTokens: deferredTokens, promptLen: n, sharedPrefix: req.SharedPrefix, submitted: time.Now(), logprobs: logprobs,
		mtp: mtp, shift: shift, drafts: drafts, reusePrompt: reusePrompt, logitBias: maps.Clone(req.LogitBias), lora: slices.Clone(req.LoRA),
	}
	if lookup {
		st.lookup = new(promptLookupGate)
		st.ngram = s.cfg.Ngram
		st.lookupText = lookupText
	}
	if s.background != nil {
		// The new request can be the one this prompt was meant for.
		s.background.finish(nil)
		s.background = nil
	}
	if background {
		st.background, s.background = true, st
	} else {
		s.enqueueLocked(st)
	}
	s.signal()
	return t, nil
}

// Metrics returns the latest iteration metrics and the current queue length.
func (s *BatchScheduler) Metrics() BatchMetrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	m := s.metrics
	m.Waiting = len(s.waiting)
	if d, ok := s.dec.(interface {
		expertStats() gpudecode.ExpertStreamStats
	}); ok {
		m.Experts = d.expertStats()
	}
	if d, ok := s.dec.(interface{ nGramReads() nlp.Qwen4RowReads }); ok {
		m.NGramReads = d.nGramReads()
	}
	return m
}

// Close cancels pending requests, waits for the current decoder call, and
// releases the decoder. Call it outside token callbacks.
func (s *BatchScheduler) Close() {
	s.mu.Lock()
	if !s.closed {
		s.closed = true
		close(s.stop)
	}
	s.mu.Unlock()
	<-s.done
}

// Let the scheduler release canceled requests, including any decoder
// resources they own. Multiple cancellations can share one queue scan.
func (s *BatchScheduler) requestCanceled() {
	s.mu.Lock()
	s.checkWaiting = true
	s.mu.Unlock()
	s.signal()
}

func (s *BatchScheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (r *scheduledBatchRequest) finish(err error) {
	if r.seq != nil {
		if seq, ok := r.seq.(promptBatchSequence); ok && err == nil && r.promptRemembered {
			seq.RememberConsumed(r.history[:r.pos])
		}
		r.seq.Release()
		r.seq = nil
	}
	if r.draftSeq != nil {
		// A stop during verification can finish before rejected guesses
		// are trimmed. Only publish KV entirely within the accepted prefix.
		if seq, ok := r.draftSeq.(promptBatchSequence); ok && err == nil && r.reusePrompt && r.draftLen <= r.pos {
			seq.RememberConsumed(r.history[:r.draftLen])
		}
		r.draftSeq.Release()
		r.draftSeq = nil
	}
	r.stopWake()
	r.stream.err = err
	close(r.stream.tokens)
}
