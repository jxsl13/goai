package serve

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
)

// anthropicRequest is a request of Anthropic's Messages API. Unlike the
// OpenAI endpoints, unknown fields are ignored: the API grows with each
// release and clients send fields such as cache_control that need no action.
type anthropicRequest struct {
	Model         string             `json:"model"`
	System        json.RawMessage    `json:"system"`
	Messages      []anthropicMessage `json:"messages"`
	MaxTokens     *int               `json:"max_tokens"`
	Temperature   *float64           `json:"temperature"`
	TopP          *float64           `json:"top_p"`
	TopK          *int               `json:"top_k"`
	StopSequences json.RawMessage    `json:"stop_sequences"`
	Stream        bool               `json:"stream"`
	Tools         []anthropicTool    `json:"tools"`
	ToolChoice    *struct {
		Type                   string `json:"type"`
		Name                   string `json:"name"`
		DisableParallelToolUse bool   `json:"disable_parallel_tool_use"`
	} `json:"tool_choice"`
	Thinking *struct {
		Type         string `json:"type"`
		BudgetTokens *int   `json:"budget_tokens"`
	} `json:"thinking"`
	OutputConfig *struct {
		Effort string `json:"effort"`
		Format *struct {
			Type   string          `json:"type"`
			Schema json.RawMessage `json:"schema"`
		} `json:"format"`
	} `json:"output_config"`
	// ExtraParams holds fields of the chat endpoint, as in llama-server.
	ExtraParams json.RawMessage `json:"extra_params"`
}

type anthropicMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type anthropicTool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description"`
	InputSchema json.RawMessage `json:"input_schema"`
	Strict      *bool           `json:"strict"`
}

// anthropicBlock is one content block of a request message.
type anthropicBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text"`
	Thinking  string          `json:"thinking"`
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Input     json.RawMessage `json:"input"`
	ToolUseID string          `json:"tool_use_id"`
	Content   json.RawMessage `json:"content"`
	Source    struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		URL       string `json:"url"`
	} `json:"source"`
}

// messages serves POST /v1/messages.
func (s *server) messages(w http.ResponseWriter, r *http.Request) {
	w = anthropicWriter{w}
	if req, ok := s.readAnthropic(w, r); ok {
		s.respond(w, r, req, true, nil, &anthropicFormat{})
	}
}

// countMessageTokens serves POST /v1/messages/count_tokens.
func (s *server) countMessageTokens(w http.ResponseWriter, r *http.Request) {
	w = anthropicWriter{w}
	req, ok := s.readAnthropic(w, r)
	if !ok || !s.servesModel(w, req.Model) {
		return
	}
	tokens, _, err := s.chatTokens(r, req)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]int{"input_tokens": len(tokens)})
}

// readAnthropic reads a Messages request as a chat request. After a failure
// it has written the error and returns false.
func (s *server) readAnthropic(w http.ResponseWriter, r *http.Request) (completionRequest, bool) {
	body, err := decodeJSONRequest[anthropicRequest](w, r, s.chatRequestBytes(), false)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return completionRequest{}, false
	}
	req, err := s.fromAnthropic(body)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return completionRequest{}, false
	}
	return req, true
}

func (s *server) fromAnthropic(in anthropicRequest) (completionRequest, error) {
	var req completionRequest
	if hasJSONValue(in.ExtraParams) {
		if err := unmarshalStrict(in.ExtraParams, &req); err != nil {
			return req, fmt.Errorf("extra_params: %w", err)
		}
	}
	req.Model, req.Stream, req.Stop, req.Messages = in.Model, in.Stream, in.StopSequences, nil
	if in.MaxTokens != nil {
		// Clients send the limit of a large hosted model.
		req.MaxTokens, req.clampMaxTokens = in.MaxTokens, true
	}
	if in.Temperature != nil {
		req.Temperature = in.Temperature
	}
	if in.TopP != nil {
		req.TopP = in.TopP
	}
	if in.TopK != nil {
		req.TopK = in.TopK
	}
	system, err := anthropicText(in.System, normalizeBillingHeader)
	if err != nil {
		return req, fmt.Errorf("system: %w", err)
	}
	if system != "" {
		req.Messages = append(req.Messages, inputMessage{Role: "system", Content: jsonString(system)})
	}
	var calls []string // IDs of the last assistant message's calls, in order
	for i, m := range in.Messages {
		converted, err := fromAnthropicMessage(m, &calls)
		if err != nil {
			return req, fmt.Errorf("messages.%d: %w", i, err)
		}
		req.Messages = append(req.Messages, converted...)
	}
	for _, t := range in.Tools {
		if t.Type != "" && t.Type != "custom" {
			return req, fmt.Errorf("tool %q: server tools of type %q are unsupported", t.Name, t.Type)
		}
		req.Tools = append(req.Tools, functionTool{Type: "function", Function: functionDefinition{
			Name: t.Name, Description: t.Description, Parameters: t.InputSchema, Strict: t.Strict}})
	}
	if c := in.ToolChoice; c != nil {
		switch c.Type {
		case "auto", "none":
			req.ToolChoice = jsonString(c.Type)
		case "any", "tool":
			return req, fmt.Errorf("tool_choice %q is unsupported", c.Type)
		default:
			return req, fmt.Errorf("unknown tool_choice %q", c.Type)
		}
		if c.DisableParallelToolUse {
			req.ParallelToolCalls = new(false)
		}
	}
	return req, s.anthropicReasoning(in, &req)
}

// anthropicReasoning applies the thinking and output_config fields. Clients
// send them for every model, so a template without a thinking mode ignores
// them.
func (s *server) anthropicReasoning(in anthropicRequest, req *completionRequest) error {
	thinks := s.cfg.Template.SupportsThinking()
	if t := in.Thinking; t != nil {
		switch t.Type {
		case "enabled", "adaptive", "disabled":
		default:
			return fmt.Errorf("unknown thinking type %q", t.Type)
		}
		if thinks {
			kwargs := chatTemplateKwargs{}
			if req.ChatTemplateKwargs != nil {
				kwargs = *req.ChatTemplateKwargs
			}
			kwargs.EnableThinking = new(t.Type != "disabled")
			req.ChatTemplateKwargs = &kwargs
			if t.Type == "enabled" && t.BudgetTokens != nil {
				req.ThinkingBudgetTokens = t.BudgetTokens
			}
		}
	}
	c := in.OutputConfig
	if c == nil {
		return nil
	}
	if thinks && c.Effort != "" {
		if in.Thinking == nil && s.cfg.Generation.EnableThinking != nil && req.ChatTemplateKwargs == nil {
			// The effort alone does not change the server's thinking mode.
			req.ChatTemplateKwargs = &chatTemplateKwargs{EnableThinking: s.cfg.Generation.EnableThinking}
		}
		req.ReasoningEffort = new(templateEffort(s.cfg.Template.Family(), c.Effort))
	}
	if f := c.Format; f != nil {
		if f.Type != "json_schema" {
			return fmt.Errorf("unknown output_config.format type %q", f.Type)
		}
		req.ResponseFormat = &responseFormat{Type: "json_schema", JSONSchema: &schemaSpec{Name: "output", Schema: f.Schema}}
	}
	return nil
}

// templateEffort returns the level of the template that is closest to one of
// Anthropic's levels. The Qwen3.8 and Qwen4 templates refuse the others.
func templateEffort(family, level string) string {
	switch {
	case (family == "qwen38" || family == "qwen4") && level == "max":
		return "xhigh"
	case family == "qwen38" && level == "high":
		return "xhigh"
	case family == "qwen4" && level == "medium":
		return "high"
	}
	return level
}

// fromAnthropicMessage converts one message. Tool results become messages of
// their own, in the order of the calls, before the rest of a user message.
func fromAnthropicMessage(m anthropicMessage, calls *[]string) ([]inputMessage, error) {
	if m.Role != "user" && m.Role != "assistant" && m.Role != "system" {
		return nil, fmt.Errorf("unknown role %q", m.Role)
	}
	blocks, err := anthropicBlocks(m.Content)
	if err != nil {
		return nil, err
	}
	out := inputMessage{Role: m.Role}
	var results []inputMessage
	var text strings.Builder
	var parts []any
	image := false
	var thought strings.Builder
	for i, b := range blocks {
		switch {
		case b.Type == "text":
			text.WriteString(b.Text)
			parts = append(parts, map[string]string{"type": "text", "text": b.Text})
		case b.Type == "image" && m.Role == "user":
			url := b.Source.URL
			switch b.Source.Type {
			case "base64":
				url = "data:" + b.Source.MediaType + ";base64," + b.Source.Data
			case "url":
			default:
				return nil, fmt.Errorf("content.%d: unsupported image source %q", i, b.Source.Type)
			}
			image = true
			parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]string{"url": url}})
		case b.Type == "thinking" && m.Role == "assistant":
			thought.WriteString(b.Thinking)
		case b.Type == "redacted_thinking" && m.Role == "assistant":
			// Only the service that wrote it can read it.
		case b.Type == "tool_use" && m.Role == "assistant":
			input := string(b.Input)
			if !hasJSONValue(b.Input) {
				input = "{}"
			}
			out.ToolCalls = append(out.ToolCalls, toolCall{ID: b.ID, Type: "function", Function: calledFunction{Name: b.Name, Arguments: input}})
		case b.Type == "tool_result" && m.Role == "user":
			result, err := anthropicText(b.Content, nil)
			if err != nil {
				return nil, fmt.Errorf("content.%d: tool_result: %w", i, err)
			}
			results = append(results, inputMessage{Role: "tool", ToolCallID: b.ToolUseID, Content: jsonString(result)})
		default:
			return nil, fmt.Errorf("content.%d: unsupported %s block %q", i, m.Role, b.Type)
		}
	}
	if m.Role == "assistant" {
		*calls = (*calls)[:0]
		for _, c := range out.ToolCalls {
			*calls = append(*calls, c.ID)
		}
	}
	slices.SortStableFunc(results, func(a, b inputMessage) int {
		return slices.Index(*calls, a.ToolCallID) - slices.Index(*calls, b.ToolCallID)
	})
	if thought.Len() > 0 {
		out.ReasoningContent = new(thought.String())
	}
	if len(parts) == 0 && len(out.ToolCalls) == 0 && out.ReasoningContent == nil {
		return results, nil
	}
	out.Content = jsonString(text.String())
	if image {
		if out.Content, err = json.Marshal(parts); err != nil {
			return nil, err
		}
	}
	return append(results, out), nil
}

// anthropicBlocks reads content given as a string or as an array of blocks.
func anthropicBlocks(raw json.RawMessage) ([]anthropicBlock, error) {
	if !hasJSONValue(raw) {
		return nil, nil
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return []anthropicBlock{{Type: "text", Text: text}}, nil
	}
	var blocks []anthropicBlock
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return nil, fmt.Errorf("content must be a string or an array of content blocks: %w", err)
	}
	return blocks, nil
}

// anthropicText joins content that may only hold text. edit, if not nil,
// changes each block.
func anthropicText(raw json.RawMessage, edit func(string) string) (string, error) {
	blocks, err := anthropicBlocks(raw)
	if err != nil {
		return "", err
	}
	var text strings.Builder
	for _, b := range blocks {
		if b.Type != "text" {
			return "", fmt.Errorf("only text is supported, got %q", b.Type)
		}
		if edit != nil {
			b.Text = edit(b.Text)
		}
		text.WriteString(b.Text)
	}
	return text.String(), nil
}

// normalizeBillingHeader makes the checksum constant that Claude Code puts at
// the start of its system prompt. It differs in every request, so without
// this no request could reuse the prompt cache. llama-server does the same.
func normalizeBillingHeader(text string) string {
	const digits = 5
	if !strings.HasPrefix(text, "x-anthropic-billing-header:") {
		return text
	}
	before, after, ok := strings.Cut(text, "cch=")
	if !ok || len(after) <= digits || after[digits] != ';' {
		return text
	}
	return before + "cch=" + strings.Repeat("f", digits) + after[digits:]
}

func jsonString(text string) json.RawMessage {
	raw, _ := json.Marshal(text) // strings always marshal
	return raw
}

// anthropicWriter makes writeError answer in the format of the Messages API.
type anthropicWriter struct{ http.ResponseWriter }

// Unwrap lets http.ResponseController reach the connection.
func (w anthropicWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w anthropicWriter) writeAPIError(status int, message string) {
	writeJSON(w, status, newAnthropicError(status, message))
}

type anthropicError struct {
	Type  string `json:"type"`
	Error struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

func newAnthropicError(status int, message string) anthropicError {
	out := anthropicError{Type: "error"}
	out.Error.Message = message
	switch {
	case status == http.StatusNotFound:
		out.Error.Type = "not_found_error"
	case status == http.StatusTooManyRequests:
		out.Error.Type = "rate_limit_error"
	case status == http.StatusServiceUnavailable:
		out.Error.Type = "overloaded_error"
	case status >= 500:
		out.Error.Type = "api_error"
	default:
		out.Error.Type = "invalid_request_error"
	}
	return out
}

type anthropicUsage struct {
	InputTokens         int `json:"input_tokens"`
	CacheCreationTokens int `json:"cache_creation_input_tokens"`
	CacheReadTokens     int `json:"cache_read_input_tokens"`
	OutputTokens        int `json:"output_tokens"`
}

func newAnthropicUsage(u *usage) anthropicUsage {
	out := anthropicUsage{InputTokens: u.PromptTokens, OutputTokens: u.CompletionTokens}
	if u.PromptDetails != nil {
		out.CacheReadTokens = u.PromptDetails.CachedTokens
		out.InputTokens -= out.CacheReadTokens
	}
	return out
}

type anthropicReply struct {
	ID           string           `json:"id"`
	Type         string           `json:"type"`
	Role         string           `json:"role"`
	Model        string           `json:"model"`
	Content      []map[string]any `json:"content"`
	StopReason   *string          `json:"stop_reason"`
	StopSequence *string          `json:"stop_sequence"`
	Usage        anthropicUsage   `json:"usage"`
}

// anthropicFormat writes one reply of the Messages API.
type anthropicFormat struct {
	started bool
	open    string // type of the open content block
	index   int    // index of the open or the next block
}

func newAnthropicReply(head replyHead) anthropicReply {
	return anthropicReply{ID: fmt.Sprintf("msg_%d_%d", head.created, head.serial), Type: "message", Role: "assistant",
		Model: head.model, Content: []map[string]any{}, Usage: newAnthropicUsage(head.usage(0))}
}

func (f *anthropicFormat) start(w http.ResponseWriter, head replyHead) error {
	if f.started {
		return nil
	}
	f.started = true
	return sendNamedEvent(w, "message_start", map[string]any{"message": newAnthropicReply(head)})
}

func (f *anthropicFormat) delta(w http.ResponseWriter, head replyHead, m message) error {
	if err := f.start(w, head); err != nil {
		return err
	}
	if text := derefString(m.ReasoningContent); text != "" {
		if err := f.write(w, "thinking", map[string]any{"thinking": "", "signature": ""}, "thinking_delta", "thinking", text); err != nil {
			return err
		}
	}
	if text := derefString(m.Content); text != "" {
		if err := f.write(w, "text", map[string]any{"text": ""}, "text_delta", "text", text); err != nil {
			return err
		}
	}
	for _, call := range m.ToolCalls {
		// Every call is a block of its own.
		if err := f.closeBlock(w); err != nil {
			return err
		}
		block := map[string]any{"id": call.ID, "name": call.Function.Name, "input": struct{}{}}
		if err := f.write(w, "tool_use", block, "input_json_delta", "partial_json", call.Function.Arguments); err != nil {
			return err
		}
	}
	return nil
}

// write appends text to a block of the given type. It first closes a block of
// another type and opens a new one with the fields of block.
func (f *anthropicFormat) write(w http.ResponseWriter, kind string, block map[string]any, deltaType, field, text string) error {
	if f.open != kind {
		if err := f.closeBlock(w); err != nil {
			return err
		}
		block["type"] = kind
		if err := sendNamedEvent(w, "content_block_start", map[string]any{"index": f.index, "content_block": block}); err != nil {
			return err
		}
		f.open = kind
	}
	return f.blockDelta(w, map[string]string{"type": deltaType, field: text})
}

func (f *anthropicFormat) blockDelta(w http.ResponseWriter, delta map[string]string) error {
	return sendNamedEvent(w, "content_block_delta", map[string]any{"index": f.index, "delta": delta})
}

func (f *anthropicFormat) closeBlock(w http.ResponseWriter) error {
	if f.open == "" {
		return nil
	}
	if f.open == "thinking" {
		// Clients wait for a signature. A local model has none to give.
		if err := f.blockDelta(w, map[string]string{"type": "signature_delta", "signature": ""}); err != nil {
			return err
		}
	}
	err := sendNamedEvent(w, "content_block_stop", map[string]any{"index": f.index})
	f.open = ""
	f.index++
	return err
}

func (f *anthropicFormat) end(w http.ResponseWriter, head replyHead, result replyResult) error {
	if err := f.start(w, head); err != nil {
		return err
	}
	if err := f.closeBlock(w); err != nil {
		return err
	}
	reason, sequence := anthropicStop(result)
	if err := sendNamedEvent(w, "message_delta", map[string]any{
		"delta": map[string]any{"stop_reason": reason, "stop_sequence": sequence},
		"usage": newAnthropicUsage(result.usage),
	}); err != nil {
		return err
	}
	return sendNamedEvent(w, "message_stop", map[string]any{})
}

func (f *anthropicFormat) whole(w http.ResponseWriter, head replyHead, result replyResult) {
	reply := newAnthropicReply(head)
	if text := derefString(result.message.ReasoningContent); text != "" {
		reply.Content = append(reply.Content, map[string]any{"type": "thinking", "thinking": text, "signature": ""})
	}
	if text := derefString(result.message.Content); text != "" {
		reply.Content = append(reply.Content, map[string]any{"type": "text", "text": text})
	}
	for _, call := range result.message.ToolCalls {
		reply.Content = append(reply.Content, map[string]any{"type": "tool_use", "id": call.ID, "name": call.Function.Name,
			"input": json.RawMessage(call.Function.Arguments)})
	}
	reason, sequence := anthropicStop(result)
	reply.StopReason, reply.StopSequence, reply.Usage = &reason, sequence, newAnthropicUsage(result.usage)
	writeJSON(w, http.StatusOK, reply)
}

func (f *anthropicFormat) fail(w http.ResponseWriter, message string) {
	_ = sendNamedEvent(w, "error", map[string]any{"error": newAnthropicError(http.StatusInternalServerError, message).Error})
}

func anthropicStop(result replyResult) (reason string, sequence *string) {
	switch {
	case result.finish == "tool_calls":
		return "tool_use", nil
	case result.finish == "length":
		return "max_tokens", nil
	case result.stop != "":
		return "stop_sequence", &result.stop
	}
	return "end_turn", nil
}
