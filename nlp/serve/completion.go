package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/jxsl13/goai/nlp"
)

const (
	// maxNativeCompletions bounds the replies to one request, and
	// parallelNativeCompletions how many of them generate at a time, so that
	// one request cannot fill the engine's queue.
	maxNativeCompletions      = 1024
	parallelNativeCompletions = 16
)

// nativeRequest is the body of llama-server's own /completion format.
type nativeRequest struct {
	completionRequest
	// NPredict is llama-server's name for max_tokens; -1 keeps the default.
	NPredict *int `json:"n_predict"`
	// NCmpl is the number of replies to each prompt; n is its alias.
	NCmpl *int `json:"n_cmpl"`
	// NIndent ends the reply before the first new line indented by less.
	NIndent int `json:"n_indent"`
	// TMaxPredictMS ends the reply at the first new line after this time.
	TMaxPredictMS int64 `json:"t_max_predict_ms"`
	// NProbs reports that many candidates per token, like logprobs.
	NProbs          *int     `json:"n_probs"`
	ReturnTokens    bool     `json:"return_tokens"`
	TimingsPerToken bool     `json:"timings_per_token"`
	ResponseFields  []string `json:"response_fields"`
	// SSEPingInterval replaces the server's interval, in seconds; -1 turns
	// the pings off.
	SSEPingInterval *int            `json:"sse_ping_interval"`
	Grammar         string          `json:"grammar"`
	JSONSchema      json.RawMessage `json:"json_schema"`
	// LogitBias also takes llama-server's list of [token or text, bias].
	LogitBias json.RawMessage `json:"logit_bias"`

	// gollama chooses slots and reuses caches itself, and llama-server has
	// no use for t_max_prompt_ms yet, which its editor plugins send.
	IDSlot       json.RawMessage `json:"id_slot"`
	NCacheReuse  json.RawMessage `json:"n_cache_reuse"`
	TMaxPromptMS json.RawMessage `json:"t_max_prompt_ms"`

	// Only the values that change nothing are accepted.
	MinKeep           int  `json:"min_keep"`
	PostSamplingProbs bool `json:"post_sampling_probs"`
	ReturnProgress    bool `json:"return_progress"`
}

// nativeChunk is one streamed part of a native reply.
type nativeChunk struct {
	Index         int            `json:"index"`
	Content       string         `json:"content"`
	Tokens        []int          `json:"tokens"`
	Stop          bool           `json:"stop"`
	Predicted     int            `json:"tokens_predicted"`
	Evaluated     int            `json:"tokens_evaluated"`
	Timings       *nativeTimings `json:"timings,omitempty"`
	Probabilities []tokenLogprob `json:"completion_probabilities,omitempty"`
}

// nativeCompletion is a whole native reply, or the last event of a stream,
// whose content and tokens are empty.
type nativeCompletion struct {
	Index         int            `json:"index"`
	Content       string         `json:"content"`
	Tokens        []int          `json:"tokens"`
	Stop          bool           `json:"stop"`
	Model         string         `json:"model"`
	Predicted     int            `json:"tokens_predicted"`
	Evaluated     int            `json:"tokens_evaluated"`
	Prompt        string         `json:"prompt"`
	HasNewLine    bool           `json:"has_new_line"`
	Truncated     bool           `json:"truncated"`
	StopType      string         `json:"stop_type"` // "eos", "word" or "limit"
	StoppingWord  string         `json:"stopping_word"`
	Cached        int            `json:"tokens_cached"` // tokens that the cache holds afterwards
	Timings       nativeTimings  `json:"timings"`
	Probabilities []tokenLogprob `json:"completion_probabilities,omitempty"`
}

type nativeTimings struct {
	CacheN              int     `json:"cache_n"`
	PromptN             int     `json:"prompt_n"`
	PromptMS            float64 `json:"prompt_ms"`
	PromptPerTokenMS    float64 `json:"prompt_per_token_ms"`
	PromptPerSecond     float64 `json:"prompt_per_second"`
	PredictedN          int     `json:"predicted_n"`
	PredictedMS         float64 `json:"predicted_ms"`
	PredictedPerTokenMS float64 `json:"predicted_per_token_ms"`
	PredictedPerSecond  float64 `json:"predicted_per_second"`
	DraftN              int     `json:"draft_n,omitempty"`
	DraftAccepted       int     `json:"draft_n_accepted,omitempty"`
}

// replyTrace follows a native reply while it is generated and applies the
// limits that depend on its text.
type replyTrace struct {
	indent      int           // least indentation of each line but the first
	limit       time.Duration // ends the reply at a new line, if positive
	ids         []int
	first, last time.Time // when the first and the last token arrived
	newLine     bool
	lineStart   bool // the text so far ends in the indentation of a line
	width       int  // of that indentation
}

func (t *replyTrace) token(id int, now time.Time) {
	if t.first.IsZero() {
		t.first = now
	}
	t.last = now
	t.ids = append(t.ids, id)
}

// text returns the part of delta that the limits allow, and whether the
// reply ends there.
func (t *replyTrace) text(delta string) (string, bool) {
	line := false
	for i := range len(delta) {
		c := delta[i]
		if t.lineStart {
			if c == ' ' || c == '\t' {
				t.width++
				continue
			}
			if t.width < t.indent {
				return delta[:i], true
			}
			t.lineStart = false
		}
		if c == '\n' {
			line, t.newLine = true, true
			t.lineStart, t.width = t.indent > 0, 0
		}
	}
	return delta, line && t.limit > 0 && t.last.Sub(t.first) > t.limit
}

// completion serves llama-server's native /completion and /completions.
func (s *server) completion(w http.ResponseWriter, r *http.Request) {
	req, err := readJSONRequest[nativeRequest](w, r, s.textRequestBytes())
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	prompts, err := s.nativePrompts(req.Prompt)
	if err == nil {
		err = s.normalizeNative(&req)
	}
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	s.respondNative(w, r, req, prompts)
}

// nativePrompts reads one prompt (a string, an array of token IDs and
// strings, or an object with prompt_string) or an array of prompts. Text
// never yields control tokens, as on /v1/completions; token IDs may.
func (s *server) nativePrompts(raw json.RawMessage) ([][]int, error) {
	var list []json.RawMessage
	if len(raw) == 0 || string(raw) == "null" {
		return nil, fmt.Errorf(`"prompt" is required`)
	}
	if raw[0] != '[' {
		list = []json.RawMessage{raw}
	} else {
		if err := json.Unmarshal(raw, &list); err != nil {
			return nil, err
		}
		if len(list) == 0 {
			return nil, fmt.Errorf(`"prompt" must not be empty`)
		}
		// An array that holds a token ID is a single prompt.
		for _, part := range list {
			if part[0] >= '0' && part[0] <= '9' || part[0] == '-' {
				list = []json.RawMessage{raw}
				break
			}
		}
	}
	prompts := make([][]int, len(list))
	for i, one := range list {
		if one[0] == '{' {
			var object struct {
				Text  json.RawMessage `json:"prompt_string"`
				Media json.RawMessage `json:"multimodal_data"`
			}
			if err := unmarshalStrict(one, &object); err != nil {
				return nil, fmt.Errorf(`"prompt": %w`, err)
			}
			if hasJSONValue(object.Media) {
				return nil, fmt.Errorf("multimodal_data is not supported; send images and audio to /v1/chat/completions")
			}
			if one = object.Text; len(one) == 0 {
				return nil, fmt.Errorf(`a "prompt" object needs a "prompt_string"`)
			}
		}
		tokens, err := s.mixedTokens(one, "prompt", s.cfg.Tokenizer.Encode)
		if err != nil {
			return nil, err
		}
		if s.cfg.BOS != nil && startsWithText(one) && (len(tokens) == 0 || tokens[0] != *s.cfg.BOS) {
			tokens = append([]int{*s.cfg.BOS}, tokens...)
		}
		prompts[i] = tokens
	}
	return prompts, nil
}

// normalizeNative checks the native fields and moves those with an OpenAI
// counterpart into the shared request.
func (s *server) normalizeNative(req *nativeRequest) error {
	switch {
	case req.MinKeep > 0:
		return fmt.Errorf("min_keep is not supported")
	case req.PostSamplingProbs:
		return fmt.Errorf("post_sampling_probs is not supported; n_probs reports the probabilities before sampling")
	case req.ReturnProgress:
		return fmt.Errorf("return_progress is not supported")
	case req.NIndent < 0:
		return fmt.Errorf("n_indent must be nonnegative")
	case req.TMaxPredictMS < -1 || req.TMaxPredictMS > math.MaxInt64/int64(time.Millisecond):
		return fmt.Errorf("t_max_predict_ms is out of range")
	case req.SSEPingInterval != nil && (*req.SSEPingInterval < -1 || *req.SSEPingInterval > math.MaxInt32):
		return fmt.Errorf("sse_ping_interval is out of range")
	}
	if req.NCmpl == nil {
		req.NCmpl = req.N
	}
	req.N = nil
	if req.NCmpl != nil && (*req.NCmpl < 1 || *req.NCmpl > maxNativeCompletions) {
		return fmt.Errorf("n_cmpl must be between 1 and %d", maxNativeCompletions)
	}
	if n := req.NPredict; n != nil && *n >= 0 {
		if req.MaxTokens != nil {
			return fmt.Errorf("set only one of n_predict and max_tokens")
		}
		// Like llama-server, 0 evaluates the prompt and returns the one
		// token that this yields.
		req.MaxTokens = new(max(*n, 1))
	}
	req.clampMaxTokens = true
	if n := req.NProbs; n != nil {
		if *n < 0 {
			return fmt.Errorf("n_probs must be nonnegative")
		}
		req.Logprobs = []byte(strconv.Itoa(*n))
	}
	if string(req.Logprobs) == "0" {
		req.Logprobs = nil // no probabilities, unlike OpenAI's logprobs: 0
	}
	req.manyStops = true
	req.grammar = req.Grammar
	if hasJSONValue(req.JSONSchema) {
		if req.Grammar != "" {
			return fmt.Errorf("set only one of grammar and json_schema")
		}
		if !jsonObject(req.JSONSchema) {
			return fmt.Errorf("json_schema must be an object")
		}
		if err := schemaGrammarInput(req.JSONSchema); err != nil {
			return err
		}
		req.schema = req.JSONSchema
	}
	bias, err := s.nativeLogitBias(req.LogitBias)
	req.completionRequest.LogitBias = bias
	return err
}

// nativeLogitBias reads a list of [token ID or text, bias] or an object of
// biases by token ID or text. Text biases each of its tokens, and the bias
// false bans a token.
func (s *server) nativeLogitBias(raw json.RawMessage) (map[int]float32, error) {
	if !hasJSONValue(raw) {
		return nil, nil
	}
	malformed := errors.New("logit_bias must be a list of [token, bias] or an object")
	bias := make(map[int]float32)
	add := func(ids []int, value json.RawMessage) error {
		var v float32
		if string(value) == "false" {
			v = float32(math.Inf(-1))
		} else if json.Unmarshal(value, &v) != nil || !(v >= -100 && v <= 100) {
			return fmt.Errorf("a logit_bias must be false or a number from -100 to 100")
		}
		for _, id := range ids {
			bias[id] = v
		}
		return nil
	}
	var object map[string]json.RawMessage
	if json.Unmarshal(raw, &object) == nil {
		for key, value := range object {
			ids := []int{0}
			var err error
			if ids[0], err = strconv.Atoi(key); err != nil {
				ids = s.cfg.Tokenizer.Encode(key)
			}
			if err := add(ids, value); err != nil {
				return nil, err
			}
		}
		return bias, nil
	}
	var list [][]json.RawMessage
	if json.Unmarshal(raw, &list) != nil {
		return nil, malformed
	}
	for _, pair := range list {
		if len(pair) != 2 {
			return nil, malformed
		}
		var id int
		var text string
		ids := []int{0}
		if json.Unmarshal(pair[0], &text) == nil {
			ids = s.cfg.Tokenizer.Encode(text)
		} else if json.Unmarshal(pair[0], &id) == nil {
			ids[0] = id
		} else {
			return nil, malformed
		}
		if err := add(ids, pair[1]); err != nil {
			return nil, err
		}
	}
	return bias, nil
}

// respondNative generates n_cmpl replies to each prompt. A single reply is
// an object, several are an array in the order of the prompts.
func (s *server) respondNative(w http.ResponseWriter, r *http.Request, req nativeRequest, prompts [][]int) {
	if req.Model == "" {
		req.Model = s.cfg.Model
	}
	model, ok := s.resolveModel(w, &req.completionRequest)
	if !ok {
		return
	}
	copies := 1
	if req.NCmpl != nil {
		copies = *req.NCmpl
	}
	if copies*len(prompts) > maxNativeCompletions {
		writeError(w, http.StatusBadRequest, "invalid_request", fmt.Sprintf("a request may ask for at most %d completions", maxNativeCompletions))
		return
	}
	jobs := make([]generationRequest, 0, copies*len(prompts))
	for _, prompt := range prompts {
		for i := range copies {
			one := req.completionRequest
			one.Prompt = nil
			if one.Seed != nil && *one.Seed != -1 {
				one.Seed = new(*one.Seed + int64(i)) // equal seeds would give equal replies
			}
			prepared, err := s.prepare(r.Context(), one, false, prompt)
			if err != nil {
				writePrepareError(w, err)
				return
			}
			prepared.matched = new(string)
			prepared.trace = &replyTrace{indent: req.NIndent, limit: time.Duration(req.TMaxPredictMS) * time.Millisecond}
			jobs = append(jobs, prepared)
		}
	}

	ctx, cancel := context.WithCancelCause(r.Context())
	defer cancel(nil)
	var send func(any) error
	stop := func() {}
	stream := &trackedWriter{ResponseWriter: w}
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		var mu sync.Mutex
		send = func(v any) error {
			mu.Lock()
			defer mu.Unlock()
			return sendEvent(stream, v)
		}
		interval := s.cfg.SSEPingInterval
		if n := req.SSEPingInterval; n != nil {
			interval = time.Duration(*n) * time.Second
		}
		if interval > 0 {
			send, stop = withPings(ctx, func() { cancel(context.Canceled) }, stream, interval, send)
		}
	}

	replies := make([]any, len(jobs))
	slots := make(chan struct{}, parallelNativeCompletions)
	var running sync.WaitGroup
	for i := range jobs {
		slots <- struct{}{}
		if ctx.Err() != nil {
			break
		}
		running.Go(func() {
			defer func() { <-slots }()
			reply, err := s.nativeReply(ctx, req, jobs[i], i, model, send)
			if err == nil && send != nil {
				err = send(reply)
			}
			if err != nil {
				cancel(err) // the first error ends the other replies
			}
			replies[i] = reply
		})
	}
	running.Wait()
	stop()
	if err := context.Cause(ctx); err != nil {
		if r.Context().Err() != nil {
			return
		}
		if !stream.written {
			writeEngineError(w, err)
		} else {
			_ = sendEvent(stream, errorResponse{Error: apiError{Message: err.Error(), Type: "server_error", Code: "generation_failed"}})
		}
		return
	}
	if send != nil {
		return
	}
	if len(replies) == 1 {
		writeJSON(w, http.StatusOK, replies[0])
		return
	}
	writeJSON(w, http.StatusOK, replies)
}

// trackedWriter records whether the reply has begun, after which an error can
// no longer set the status.
type trackedWriter struct {
	http.ResponseWriter
	written bool
}

func (w *trackedWriter) Write(p []byte) (int, error) {
	w.written = true
	return w.ResponseWriter.Write(p)
}

func (w *trackedWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// nativeReply generates one reply and streams its text through send, if set.
// It returns the whole reply or the last event of the stream.
func (s *server) nativeReply(ctx context.Context, req nativeRequest, job generationRequest, index int, model string, send func(any) error) (any, error) {
	start := time.Now()
	stream, err := s.cfg.Engine.Submit(ctx, job.batch)
	if err != nil {
		return nil, err
	}
	if _, ok := stream.(scoredStream); job.logprobs && !ok {
		return nil, fmt.Errorf("%w: n_probs is not supported by this engine", ErrInvalidRequest)
	}
	s.stats.requests.Add(1)
	prompt, trace := len(job.batch.Prompt), job.trace
	s.stats.promptTokens.Add(uint64(prompt))

	sent := 0
	var emit func(choice) error
	if send != nil {
		emit = func(c choice) error {
			chunk := nativeChunk{Index: index, Content: *c.Text, Tokens: trace.ids[sent:], Predicted: len(trace.ids), Evaluated: prompt}
			sent = len(trace.ids)
			if scores, ok := c.Logprobs.(*choiceLogprobs); ok {
				chunk.Probabilities = scores.Content
			}
			if req.TimingsPerToken {
				chunk.Timings = new(trace.timings(stream, prompt, start))
			}
			return send(chunk)
		}
	}
	finish, text, _, tokens, scores, err := s.generate(ctx, stream, job, start, emit, false)
	if err != nil {
		return nil, err
	}
	reply := nativeCompletion{
		Index: index, Content: text, Tokens: []int{}, Stop: true, Model: model,
		Predicted: tokens, Evaluated: prompt, Prompt: s.cfg.Tokenizer.Decode(job.batch.Prompt),
		HasNewLine: trace.newLine, StopType: "eos", StoppingWord: *job.matched,
		// The last token is not evaluated.
		Cached: prompt + max(0, tokens-1), Timings: trace.timings(stream, prompt, start),
	}
	if finish == "length" {
		reply.StopType = "limit"
		reply.Truncated = !s.cfg.ContextShift && prompt+tokens >= s.cfg.Context
	} else if reply.StoppingWord != "" {
		reply.StopType = "word"
	}
	if send == nil {
		if req.ReturnTokens {
			reply.Tokens = trace.ids
		}
		if scores != nil {
			// Leave out the stop string's tokens, counted as llama-server does.
			word := 0
			if reply.StoppingWord != "" {
				word = len(s.cfg.Tokenizer.Encode(reply.StoppingWord))
			}
			reply.Probabilities = scores.Content[:max(0, len(scores.Content)-word)]
		}
	}
	if len(req.ResponseFields) == 0 {
		return reply, nil
	}
	return selectFields(reply, req.ResponseFields)
}

func (t *replyTrace) timings(stream Stream, prompt int, start time.Time) nativeTimings {
	out := nativeTimings{PromptN: prompt, PredictedN: len(t.ids)}
	if cache, ok := stream.(interface{ CachedPromptTokens() int }); ok {
		out.CacheN = cache.CachedPromptTokens()
		out.PromptN -= out.CacheN
	}
	rate := func(d time.Duration, n int) (ms, each, perSecond float64) {
		ms = float64(d) / float64(time.Millisecond)
		if n > 0 && ms > 0 {
			each, perSecond = ms/float64(n), 1000*float64(n)/ms
		}
		return ms, each, perSecond
	}
	if !t.first.IsZero() {
		out.PromptMS, out.PromptPerTokenMS, out.PromptPerSecond = rate(t.first.Sub(start), out.PromptN)
		// The first token comes with the prompt.
		out.PredictedMS, out.PredictedPerTokenMS, out.PredictedPerSecond = rate(t.last.Sub(t.first), len(t.ids)-1)
	}
	if speculative, ok := stream.(interface{ SpeculationStats() nlp.SpecStats }); ok {
		stats := speculative.SpeculationStats()
		out.DraftN, out.DraftAccepted = stats.Proposed, stats.Accepted
	}
	return out
}

// selectFields keeps the named fields of v. A path like "timings/prompt_n"
// becomes one field with that name, and missing fields are left out.
func selectFields(v any, paths []string) (map[string]json.RawMessage, error) {
	data, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	out := make(map[string]json.RawMessage, len(paths))
	for _, path := range paths {
		value := json.RawMessage(data)
		for key := range strings.SplitSeq(path, "/") {
			var object map[string]json.RawMessage
			if json.Unmarshal(value, &object) != nil {
				value = nil
				break
			}
			value = object[key]
		}
		if value != nil {
			out[path] = value
		}
	}
	return out, nil
}
