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
)

func (s *server) complete(w http.ResponseWriter, r *http.Request, chat bool) {
	req, err := readJSONRequest[completionRequest](w, r)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return
	}
	if !s.acceptsModel(req.Model) {
		writeError(w, http.StatusNotFound, "model_not_found", fmt.Sprintf("model %q is unavailable", req.Model))
		return
	}
	prepared, err := s.prepare(req, chat)
	if err != nil {
		code := "invalid_request"
		if errors.Is(err, errContext) {
			code = "context_length_exceeded"
		}
		writeError(w, http.StatusBadRequest, code, err.Error())
		return
	}

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	start := time.Now()
	stream, err := s.cfg.Engine.Submit(ctx, prepared.batch)
	if err != nil {
		writeEngineError(w, err)
		return
	}
	serial := s.stats.requests.Add(1)
	promptTokens := len(prepared.batch.Prompt)
	s.stats.promptTokens.Add(uint64(promptTokens))
	id := fmt.Sprintf("cmpl-%d-%d", s.created, serial)
	object := "text_completion"
	if chat {
		id = "chat" + id
		object = "chat.completion"
	}
	response := completionResponse{ID: id, Object: object, Created: time.Now().Unix(), Model: s.cfg.Model}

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
		if chat {
			if err := send(choice{Delta: &message{Role: "assistant"}}); err != nil {
				return
			}
		}
	}
	finish, text, tokens, err := s.generate(ctx, stream, prepared, start, send, chat)
	if err != nil {
		if req.Stream {
			if ctx.Err() == nil {
				_ = sendEvent(w, errorResponse{Error: apiError{Message: err.Error(), Type: "server_error", Code: "generation_failed"}})
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
				_ = http.NewResponseController(w).Flush()
			}
		} else {
			writeEngineError(w, err)
		}
		return
	}

	reply := message{Role: "assistant", Content: &text}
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
	counts := &usage{PromptTokens: promptTokens, CompletionTokens: tokens, TotalTokens: promptTokens + tokens}
	if cache, ok := stream.(interface{ CachedPromptTokens() int }); ok {
		counts.PromptDetails = &promptTokenDetails{CachedTokens: cache.CachedPromptTokens()}
	}
	if speculative, ok := stream.(interface{ SpeculationStats() nlp.SpecStats }); ok {
		if stats := speculative.SpeculationStats(); stats.Proposed > 0 {
			counts.CompletionDetails = &completionTokenDetails{
				AcceptedPredictionTokens: stats.Accepted,
				RejectedPredictionTokens: stats.Proposed - stats.Accepted,
			}
		}
	}
	if !req.Stream {
		response.Choices = []choice{{FinishReason: &finish}}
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
		if err := send(choice{Delta: &message{Content: reply.Content, ToolCalls: reply.ToolCalls}}); err != nil {
			return
		}
	}
	end := choice{FinishReason: &finish}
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

func (s *server) generate(ctx context.Context, stream Stream, req generationRequest, start time.Time,
	send func(choice) error, chat bool) (finish, text string, tokens int, err error) {
	var filter textFilter
	var visible strings.Builder
	var last time.Time
	finish = "length"
	emit := func(piece string) error {
		if piece == "" {
			return nil
		}
		if send == nil || len(req.tools) > 0 {
			visible.WriteString(piece)
			return nil
		}
		if chat {
			return send(choice{Delta: &message{Content: &piece}})
		}
		return send(choice{Text: &piece})
	}
	var prev []int
	for tokens < req.batch.MaxNew {
		id, err := stream.Next(ctx)
		if errors.Is(err, io.EOF) {
			finish = "stop"
			break
		}
		if err != nil {
			return "", "", tokens, err
		}
		tokens++
		now := time.Now()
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
		piece := s.cfg.Tokenizer.Decode([]int{id})
		switch s.cfg.Tokenizer.(type) {
		case *nlp.SPM, *nlp.Unigram:
			// These tokenizers strip the initial dummy space of each decode.
			if len(prev) != 0 {
				both := s.cfg.Tokenizer.Decode([]int{prev[0], id})
				piece = strings.TrimPrefix(both, s.cfg.Tokenizer.Decode(prev))
			}
			prev = append(prev[:0], id)
		}
		delta, hit := filter.push(piece, req.stops)
		if err := emit(delta); err != nil {
			return "", "", tokens, err
		}
		if hit {
			finish = "stop"
			break
		}
	}
	if err := emit(strings.ToValidUTF8(filter.pending, "\uFFFD")); err != nil {
		return "", "", tokens, err
	}
	return finish, visible.String(), tokens, nil
}

type textFilter struct{ pending string }

func (f *textFilter) push(piece string, stops []string) (string, bool) {
	f.pending += piece
	end, hold := len(f.pending), 0
	hit := false
	for _, stop := range stops {
		if idx := strings.Index(f.pending, stop); idx >= 0 {
			end, hit = min(end, idx), true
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
