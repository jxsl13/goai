package serve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// chatRequestBytes limits a chat request, which may carry media.
func (s *server) chatRequestBytes() int64 {
	limit := s.textRequestBytes()
	if s.cfg.Vision != nil {
		limit = s.cfg.Vision.maxBytes()
	}
	if s.cfg.Audio != nil {
		if s.cfg.Vision == nil {
			limit = s.cfg.Audio.MaxBytes
		} else {
			limit = min(limit, s.cfg.Audio.MaxBytes)
		}
	}
	return limit
}

func (s *server) complete(w http.ResponseWriter, r *http.Request, chat bool) {
	limit := s.textRequestBytes()
	if chat {
		limit = s.chatRequestBytes()
	}
	req, err := readJSONRequest[completionRequest](w, r, limit)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	s.respond(w, r, req, chat, nil)
}

// resolveModel returns the name of the requested model, after selecting its
// adapter if it names one. It answers the request if there is no such model.
func (s *server) resolveModel(w http.ResponseWriter, req *completionRequest) (string, bool) {
	if id, named := s.loraModels[req.Model]; named {
		if req.LoRA != nil {
			writeError(w, http.StatusBadRequest, "invalid_request", "a named LoRA model cannot be combined with a lora list")
			return "", false
		}
		req.LoRA = []loraEntry{{ID: id, Scale: 1}}
		return req.Model, true
	}
	if !s.acceptsModel(req.Model) {
		writeError(w, http.StatusNotFound, "model_not_found", fmt.Sprintf("model %q is unavailable", req.Model))
		return "", false
	}
	return s.cfg.Model, true
}

func writePrepareError(w http.ResponseWriter, err error) {
	code := "invalid_request"
	if errors.Is(err, errContext) {
		code = "context_length_exceeded"
	}
	writeError(w, http.StatusBadRequest, code, err.Error())
}

// respond shares generation between the OpenAI endpoints and the chat APIs
// of others, which set format.
func (s *server) respond(w http.ResponseWriter, r *http.Request, req completionRequest, chat bool, format replyFormat) {
	model, ok := s.resolveModel(w, &req)
	if !ok {
		return
	}
	prepared, err := s.prepare(r.Context(), req, chat, nil)
	if err != nil {
		writePrepareError(w, err)
		return
	}

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	start := time.Now()
	var stream Stream
	if media := prepared.media; media != nil {
		if prepared.logprobs {
			kind := "image"
			if media.samples != nil {
				kind = "audio"
			}
			writeError(w, http.StatusBadRequest, "invalid_request", "logprobs are not supported with "+kind+" input")
			return
		}
		batch := prepared.batch
		batch.ContextShift = nil
		if media.samples != nil {
			stream, err = s.cfg.Audio.Engine.SubmitAudio(ctx, AudioRequest{BatchRequest: batch, Suffix: media.suffix, Samples: media.samples})
		} else {
			stream, err = s.cfg.Vision.Engine.SubmitImage(ctx, ImageRequest{BatchRequest: batch, Suffix: media.suffix, Image: media.image})
		}
	} else {
		stream, err = s.cfg.Engine.Submit(ctx, prepared.batch)
	}
	if err != nil {
		writeEngineError(w, err)
		return
	}
	if _, ok := stream.(scoredStream); prepared.logprobs && !ok {
		writeError(w, http.StatusBadRequest, "invalid_request", "logprobs are not supported by this engine")
		return
	}
	serial := s.stats.requests.Add(1)
	promptTokens := len(prepared.batch.Prompt)
	if counted, ok := stream.(interface{ PromptTokens() int }); ok {
		promptTokens = counted.PromptTokens()
	}
	s.stats.promptTokens.Add(uint64(promptTokens))
	id := fmt.Sprintf("cmpl-%d-%d", s.created, serial)
	object := "text_completion"
	if chat {
		id = "chat" + id
		object = "chat.completion"
	}
	response := completionResponse{ID: id, Object: object, Created: time.Now().Unix(), Model: model}

	countTokens := func(output int) *usage {
		counts := &usage{PromptTokens: promptTokens, CompletionTokens: output, TotalTokens: promptTokens + output}
		if cache, ok := stream.(interface{ CachedPromptTokens() int }); ok {
			counts.PromptDetails = &promptTokenDetails{CachedTokens: cache.CachedPromptTokens()}
		}
		return counts
	}
	head := replyHead{created: s.created, serial: serial, model: model, usage: countTokens}

	var send func(choice) error
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		if chat {
			response.Object += ".chunk"
		}
		send = func(c choice) error {
			response.Choices = []choice{c}
			return sendEvent(w, response)
		}
		if format != nil {
			send = func(c choice) error { return format.delta(w, head, *c.Delta) }
		} else if chat {
			if err := send(choice{Delta: &message{Role: "assistant"}}); err != nil {
				return
			}
		}
	}
	if s.cfg.PrefillToolTurn != nil && len(prepared.tools) > 0 && prepared.media == nil {
		prepared.generated = new([]int)
	}
	var matched string
	prepared.matched = &matched
	var stopPings func()
	if send != nil && s.cfg.SSEPingInterval > 0 {
		send, stopPings = withPings(ctx, cancel, w, s.cfg.SSEPingInterval, send)
		defer stopPings()
	}
	finish, text, reasoning, tokens, scores, err := s.generate(ctx, stream, prepared, start, send, chat)
	if stopPings != nil {
		stopPings()
	}
	if err != nil {
		if req.Stream {
			if ctx.Err() == nil && format != nil {
				format.fail(w, head, err.Error())
			} else if ctx.Err() == nil {
				_ = sendEvent(w, errorResponse{Error: apiError{Message: err.Error(), Type: "server_error", Code: "generation_failed"}})
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				_ = http.NewResponseController(w).Flush()
			}
		} else {
			writeEngineError(w, err)
		}
		return
	}

	if p := prepared.prefill; p != nil && !req.Stream && format == nil {
		// With reasoning_format none the restored thinking prefix in the
		// content already holds a continued thought.
		if p.reasoning != "" && (prepared.reasoning == nil || prepared.reasoning.extract) {
			reasoning = new(p.reasoning + derefString(reasoning))
		}
		text = p.content + text
	}
	reply := message{Role: "assistant", Content: &text, ReasoningContent: reasoning}
	if len(prepared.tools) > 0 {
		calls, visible, _ := nlp.ParseToolCalls(s.cfg.Template.Family(), text, prepared.tools...)
		if req.ParallelToolCalls != nil && !*req.ParallelToolCalls && len(calls) > 1 {
			calls = calls[:1]
		}
		for i, call := range calls {
			if !slices.ContainsFunc(req.Tools, func(t functionTool) bool { return t.Function.Name == call.Name }) {
				reply.ToolCalls = nil
				break
			}
			reply.ToolCalls = append(reply.ToolCalls, toolCall{
				ID: fmt.Sprintf("call-%d-%d", serial, i), Type: "function",
				Function: calledFunction{Name: call.Name, Arguments: string(call.Arguments)},
			})
		}
		if len(reply.ToolCalls) > 0 {
			finish = "tool_calls"
			visible = strings.TrimSpace(visible)
			if visible == "" {
				reply.Content = nil
			} else {
				reply.Content = &visible
			}
		}
	}
	if len(reply.ToolCalls) > 0 && prepared.generated != nil {
		// Rendering a long conversation again must not delay the reply.
		defer func() { go s.prefillToolTurn(req, prepared, reply, serial) }()
	}
	counts := countTokens(tokens)
	if speculative, ok := stream.(interface{ SpeculationStats() nlp.SpecStats }); ok {
		if stats := speculative.SpeculationStats(); stats.Proposed > 0 {
			counts.CompletionDetails = &completionTokenDetails{
				AcceptedPredictionTokens: stats.Accepted,
				RejectedPredictionTokens: stats.Proposed - stats.Accepted,
			}
		}
	}
	result := replyResult{message: reply, finish: finish, stop: matched, usage: counts}
	if !req.Stream && format != nil {
		format.whole(w, head, result)
		return
	}
	if !req.Stream {
		response.Choices = []choice{{FinishReason: &finish, Logprobs: scores}}
		if chat {
			response.Choices[0].Message = &reply
		} else {
			response.Choices[0].Text = &text
		}
		response.Usage = counts
		writeJSON(w, http.StatusOK, response)
		return
	}
	if len(prepared.tools) > 0 {
		for i := range reply.ToolCalls {
			reply.ToolCalls[i].Index = new(i)
		}
		// Reasoning and content travel in separate deltas, as without tools.
		if reply.ReasoningContent != nil {
			if err := send(choice{Delta: &message{ReasoningContent: reply.ReasoningContent}}); err != nil {
				return
			}
		}
		if err := send(choice{Delta: &message{Content: reply.Content, ToolCalls: reply.ToolCalls}, Logprobs: scores}); err != nil {
			return
		}
		scores = nil
	}
	if format != nil {
		_ = format.end(w, head, result)
		return
	}
	end := choice{FinishReason: &finish}
	if scores != nil && len(scores.Content) > 0 {
		end.Logprobs = scores // tokens whose text the stop filter held back
	}
	if chat {
		end.Delta = &message{}
	} else {
		end.Text = new("")
	}
	if err := send(end); err != nil {
		return
	}
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		response.Choices, response.Usage = []choice{}, counts
		if err := sendEvent(w, response); err != nil {
			return
		}
	}
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	_ = http.NewResponseController(w).Flush()
}

func derefString(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

func sendEvent(w http.ResponseWriter, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}

// scoredStream is a Stream that also reports each token's log probabilities.
type scoredStream interface {
	NextToken(context.Context) (gpu.BatchToken, error)
}

// generate streams the reply through send, or collects it when send is nil
// or tools are active. With logprobs it returns the scores not yet sent: all
// of them when collecting, otherwise those of tokens whose text is still held
// back. Streamed chunks carry the scores of the tokens they complete. A chat
// reply's thinking block goes to reasoning, which is nil when none opened.
func (s *server) generate(ctx context.Context, stream Stream, req generationRequest, start time.Time,
	send func(choice) error, chat bool) (finish, text string, reasoning *string, tokens int, scores *choiceLogprobs, err error) {
	var filter textFilter
	var visible, thought strings.Builder
	var last time.Time
	finish = "length"
	collect := send == nil || len(req.tools) > 0
	if req.logprobs {
		scores = &choiceLogprobs{Content: []tokenLogprob{}}
	}
	var split *reasoningSplitter
	prefix := ""
	if chat && req.reasoning != nil {
		if req.reasoning.extract {
			split = newReasoningSplitter(req.reasoning)
		} else if req.prefill == nil || send == nil {
			// Streamed continuations carry only new text.
			prefix = req.reasoning.prefix
		}
	}
	deliver := func(piece string, reasoning bool) error {
		if piece == "" {
			return nil
		}
		if collect {
			if reasoning {
				thought.WriteString(piece)
			} else {
				visible.WriteString(piece)
			}
			return nil
		}
		c := choice{Text: &piece}
		if chat {
			c = choice{Delta: &message{Content: &piece}}
			if reasoning {
				c = choice{Delta: &message{ReasoningContent: &piece}}
			}
		}
		if scores != nil {
			c.Logprobs, scores = scores, &choiceLogprobs{Content: []tokenLogprob{}}
		}
		return send(c)
	}
	emit := func(piece string, final bool) error {
		if split == nil {
			if prefix != "" && (piece != "" || final) {
				piece, prefix = prefix+piece, ""
			}
			return deliver(piece, false)
		}
		thinking, content := split.push(piece, final)
		if err := deliver(thinking, true); err != nil {
			return err
		}
		return deliver(content, false)
	}
	var transcriptStart *int
	if req.media != nil && req.media.samples != nil && !s.cfg.Generation.Special {
		transcriptStart = s.cfg.Audio.TranscriptStart
	}
	scored, _ := stream.(scoredStream)
	var prev []int
	if _, ok := s.cfg.Tokenizer.(*nlp.SPM); ok && req.continuePrompt && len(req.batch.Prompt) > 0 {
		// Seed a separate slice because the loop overwrites prev in place.
		prev = []int{req.batch.Prompt[len(req.batch.Prompt)-1]}
	}
	for tokens < req.batch.MaxNew {
		var token gpu.BatchToken
		var err error
		if req.logprobs {
			token, err = scored.NextToken(ctx)
		} else {
			token.ID, err = stream.Next(ctx)
		}
		id := token.ID
		if errors.Is(err, io.EOF) {
			finish = "stop"
			break
		}
		if err != nil {
			return "", "", nil, tokens, nil, err
		}
		tokens++
		if req.generated != nil {
			*req.generated = append(*req.generated, id)
		}
		now := time.Now()
		if req.trace != nil {
			req.trace.token(id, now)
		}
		if last.IsZero() {
			s.stats.ttft.observe(now.Sub(start))
		} else {
			s.stats.itl.observe(now.Sub(last))
		}
		last = now
		s.stats.outputTokens.Add(1)
		if slices.Contains(s.cfg.EOS, id) {
			if req.ignoreEOS {
				continue
			}
			finish = "stop"
			break
		}
		if transcriptStart != nil {
			if id == *transcriptStart {
				transcriptStart = nil
			}
			continue
		}
		piece := s.tokenPiece(prev, id)
		if scores != nil {
			scores.Content = append(scores.Content, s.tokenLogprob(prev, piece, token))
		}
		switch s.cfg.Tokenizer.(type) {
		case *nlp.SPM, *nlp.Unigram:
			prev = append(prev[:0], id)
		}
		delta, hit := filter.push(piece, req.stops)
		cut := false
		if req.trace != nil {
			delta, cut = req.trace.text(delta)
		}
		if err := emit(delta, false); err != nil {
			return "", "", nil, tokens, nil, err
		}
		if cut {
			break
		}
		if hit {
			finish = "stop"
			if req.matched != nil {
				*req.matched = filter.matched
			}
			break
		}
	}
	rest := strings.ToValidUTF8(filter.pending, "\uFFFD")
	if req.trace != nil {
		var cut bool
		if rest, cut = req.trace.text(rest); cut {
			finish = "length"
		}
	}
	if err := emit(rest, true); err != nil {
		return "", "", nil, tokens, nil, err
	}
	if thought.Len() > 0 {
		reasoning = new(thought.String())
	}
	return finish, visible.String(), reasoning, tokens, scores, nil
}

// tokenPiece is the text id adds after prev, the previous generated token.
func (s *server) tokenPiece(prev []int, id int) string {
	_, piece := s.tokenPieces(prev, id)
	return piece
}

// tokenPieces returns the text of id at the start of a reply and after prev.
func (s *server) tokenPieces(prev []int, id int) (string, string) {
	piece := s.cfg.Tokenizer.Decode([]int{id})
	if !s.cfg.Generation.Special && s.hiddenControl(piece, id) {
		return "", ""
	}
	switch s.cfg.Tokenizer.(type) {
	case *nlp.SPM, *nlp.Unigram:
		// These tokenizers strip the initial dummy space of each decode.
		if len(prev) != 0 {
			both := s.cfg.Tokenizer.Decode([]int{prev[0], id})
			return piece, strings.TrimPrefix(both, s.cfg.Tokenizer.Decode(prev))
		}
	}
	return piece, piece
}

// hiddenControl reports whether id is a control or unknown token whose text
// replies leave out, as llama-server does without --special. piece is its
// text; the parser markers of the template stay.
func (s *server) hiddenControl(piece string, id int) bool {
	if piece == "" || !s.cfg.Tokenizer.ContainsControlToken(piece) ||
		!slices.Equal(s.cfg.Tokenizer.EncodeSpecial(piece), []int{id}) {
		return false
	}
	return !slices.Contains(s.cfg.Template.PreservedTokens(), piece)
}

// tokenLogprob formats a generated token's scores. The scheduler lists the
// sampled token first, then the top candidates.
func (s *server) tokenLogprob(prev []int, piece string, token gpu.BatchToken) tokenLogprob {
	out := tokenLogprob{ID: token.ID, Token: piece, Bytes: tokenBytes(piece), TopLogprobs: []topLogprob{}}
	if len(token.Logprobs) == 0 {
		return out
	}
	out.Logprob = float64(token.Logprobs[0].Logprob)
	for _, c := range token.Logprobs[1:] {
		text := s.tokenPiece(prev, c.ID)
		out.TopLogprobs = append(out.TopLogprobs, topLogprob{ID: c.ID, Token: text, Bytes: tokenBytes(text), Logprob: float64(c.Logprob)})
	}
	return out
}

func tokenBytes(text string) []int {
	out := make([]int, len(text))
	for i := range len(text) {
		out[i] = int(text[i])
	}
	return out
}

type textFilter struct {
	pending string
	matched string // the stop string that push found
}

func (f *textFilter) push(piece string, stops []string) (string, bool) {
	f.pending += piece
	end, hold := len(f.pending), 0
	hit := false
	for _, stop := range stops {
		if idx := strings.Index(f.pending, stop); idx >= 0 {
			if !hit || idx < end {
				end, hit, f.matched = idx, true, stop
			}
		}
		for n := min(len(stop)-1, len(f.pending)); n > hold; n-- {
			if strings.HasSuffix(f.pending, stop[:n]) {
				hold = n
				break
			}
		}
	}
	if hit {
		out := strings.ToValidUTF8(f.pending[:end], "\uFFFD")
		f.pending = ""
		return out, true
	}
	end = len(f.pending) - hold
	// A byte-level token may end in the middle of a UTF-8 rune.
	valid := 0
	for valid < end && utf8.FullRuneInString(f.pending[valid:end]) {
		_, n := utf8.DecodeRuneInString(f.pending[valid:end])
		valid += n
	}
	out := strings.ToValidUTF8(f.pending[:valid], "\uFFFD")
	f.pending = f.pending[valid:]
	return out, false
}
