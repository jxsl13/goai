package serve

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// responsesRequest is a request of OpenAI's Responses API. Unknown fields are
// ignored, because clients send many that need no action on a local model.
type responsesRequest struct {
	Model              string          `json:"model"`
	Input              json.RawMessage `json:"input"`
	Instructions       *string         `json:"instructions"`
	MaxOutputTokens    *int            `json:"max_output_tokens"`
	Temperature        *float64        `json:"temperature"`
	TopP               *float64        `json:"top_p"`
	Stream             bool            `json:"stream"`
	Tools              json.RawMessage `json:"tools"`
	ToolChoice         json.RawMessage `json:"tool_choice"`
	ParallelToolCalls  *bool           `json:"parallel_tool_calls"`
	PreviousResponseID string          `json:"previous_response_id"`
	Conversation       json.RawMessage `json:"conversation"`
	Background         bool            `json:"background"`
	Reasoning          *struct {
		Effort string `json:"effort"`
	} `json:"reasoning"`
	Text *struct {
		Format *struct {
			Type        string          `json:"type"`
			Name        string          `json:"name"`
			Description string          `json:"description"`
			Strict      *bool           `json:"strict"`
			Schema      json.RawMessage `json:"schema"`
		} `json:"format"`
	} `json:"text"`
	// ExtraParams holds fields of the chat endpoint, as in llama-server.
	ExtraParams json.RawMessage `json:"extra_params"`
}

// responsesItem is one item of the input list.
type responsesItem struct {
	Type      string          `json:"type"`
	Role      string          `json:"role"`
	Content   json.RawMessage `json:"content"`
	CallID    string          `json:"call_id"`
	Name      string          `json:"name"`
	Arguments string          `json:"arguments"`
	Output    json.RawMessage `json:"output"`
}

type responsesPart struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	Refusal  string `json:"refusal"`
	ImageURL string `json:"image_url"`
}

// responses serves POST /v1/responses.
func (s *server) responses(w http.ResponseWriter, r *http.Request) {
	if in, req, ok := s.readResponses(w, r); ok {
		s.respond(w, r, req, true, nil, &responsesFormat{request: in})
	}
}

// countResponseTokens serves POST /v1/responses/input_tokens.
func (s *server) countResponseTokens(w http.ResponseWriter, r *http.Request) {
	_, req, ok := s.readResponses(w, r)
	if !ok || !s.servesModel(w, req.Model) {
		return
	}
	tokens, _, err := s.chatTokens(r, req)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	writeTokenCount(w, len(tokens))
}

// readResponses reads a Responses request as a chat request. After a failure
// it has written the error and returns false.
func (s *server) readResponses(w http.ResponseWriter, r *http.Request) (in responsesRequest, req completionRequest, ok bool) {
	in, err := decodeJSONRequest[responsesRequest](w, r, s.chatRequestBytes(), false)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_body", err.Error())
		return in, req, false
	}
	if req, err = s.fromResponses(in); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return in, req, false
	}
	return in, req, true
}

func (s *server) fromResponses(in responsesRequest) (completionRequest, error) {
	var req completionRequest
	if hasJSONValue(in.ExtraParams) {
		if err := unmarshalStrict(in.ExtraParams, &req); err != nil {
			return req, fmt.Errorf("extra_params: %w", err)
		}
	}
	if in.PreviousResponseID != "" || hasJSONValue(in.Conversation) || in.Background {
		return req, errors.New("responses are not stored: previous_response_id, conversation and background are unsupported, send the whole input")
	}
	req.Model, req.Stream, req.ParallelToolCalls, req.ToolChoice = in.Model, in.Stream, in.ParallelToolCalls, in.ToolChoice
	if in.MaxOutputTokens != nil {
		req.MaxTokens, req.clampMaxTokens = in.MaxOutputTokens, true
	}
	if in.Temperature != nil {
		req.Temperature = in.Temperature
	}
	if in.TopP != nil {
		req.TopP = in.TopP
	}
	if r := in.Reasoning; r != nil && r.Effort != "" && s.cfg.Template.SupportsThinking() {
		req.ReasoningEffort = new(templateEffort(s.cfg.Template.Family(), r.Effort))
	}
	if in.Text != nil && in.Text.Format != nil {
		f := in.Text.Format
		req.ResponseFormat = &responseFormat{Type: f.Type}
		if f.Type == "json_schema" {
			req.ResponseFormat.JSONSchema = &schemaSpec{Name: f.Name, Description: f.Description, Strict: f.Strict, Schema: f.Schema}
		}
	}
	var err error
	if req.Tools, err = responsesTools(in.Tools); err != nil {
		return req, err
	}
	req.Messages, err = responsesMessages(in)
	return req, err
}

// responsesTools returns the function tools. Clients such as Codex always
// offer tools that a hosted service runs or that have no JSON arguments.
// Like llama-server, gollama does not show these to the model.
func responsesTools(raw json.RawMessage) ([]functionTool, error) {
	if !hasJSONValue(raw) {
		return nil, nil
	}
	var tools []struct {
		Type        string          `json:"type"`
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	}
	if err := json.Unmarshal(raw, &tools); err != nil {
		return nil, fmt.Errorf("tools: %w", err)
	}
	var out []functionTool
	for _, t := range tools {
		if t.Type != "function" {
			continue
		}
		if !hasJSONValue(t.Parameters) {
			t.Parameters = nil
		}
		out = append(out, functionTool{Type: "function", Function: functionDefinition{Name: t.Name, Description: t.Description, Parameters: t.Parameters}})
	}
	return out, nil
}

func responsesMessages(in responsesRequest) ([]inputMessage, error) {
	var items []responsesItem
	var text string
	switch {
	case !hasJSONValue(in.Input):
		return nil, errors.New("input is required")
	case json.Unmarshal(in.Input, &text) == nil:
		items = []responsesItem{{Role: "user", Content: in.Input}}
	default:
		if err := json.Unmarshal(in.Input, &items); err != nil {
			return nil, fmt.Errorf("input must be a string or an array of items: %w", err)
		}
	}
	var system []string // instructions and the system messages before any other
	if in.Instructions != nil && *in.Instructions != "" {
		system = append(system, *in.Instructions)
	}
	var out []inputMessage
	// assistant returns the message that the items of one turn share.
	assistant := func() *inputMessage {
		if len(out) == 0 || out[len(out)-1].Role != "assistant" {
			out = append(out, inputMessage{Role: "assistant", Content: jsonString("")})
		}
		return &out[len(out)-1]
	}
	for i, item := range items {
		if item.Type == "" && item.Role != "" {
			item.Type = "message"
		}
		var content string
		var err error
		switch item.Type {
		case "message":
			var raw json.RawMessage
			content, raw, err = responsesContent(item.Content, item.Role == "user")
			switch {
			case err != nil:
			case item.Role == "assistant":
				m := assistant()
				before, _ := messageText(m.Content)
				m.Content = jsonString(before + content)
			case item.Role == "user":
				out = append(out, inputMessage{Role: "user", Content: raw})
			case (item.Role == "system" || item.Role == "developer") && len(out) == 0:
				system = append(system, content)
			case item.Role == "system" || item.Role == "developer":
				out = append(out, inputMessage{Role: "system", Content: raw})
			default:
				err = fmt.Errorf("unknown role %q", item.Role)
			}
		case "reasoning":
			// Without content the reasoning is encrypted or left out.
			if hasJSONValue(item.Content) {
				if content, _, err = responsesContent(item.Content, false); err == nil && content != "" {
					m := assistant()
					m.ReasoningContent = new(derefString(m.ReasoningContent) + content)
				}
			}
		case "function_call":
			if strings.TrimSpace(item.Arguments) == "" {
				item.Arguments = "{}" // a call without arguments
			}
			m := assistant()
			m.ToolCalls = append(m.ToolCalls, toolCall{ID: item.CallID, Type: "function", Function: calledFunction{Name: item.Name, Arguments: item.Arguments}})
		case "function_call_output":
			if content, _, err = responsesContent(item.Output, false); err == nil {
				out = append(out, inputMessage{Role: "tool", ToolCallID: item.CallID, Content: jsonString(content)})
			}
		default:
			err = fmt.Errorf("items of type %q are unsupported", item.Type)
		}
		if err != nil {
			return nil, fmt.Errorf("input.%d: %w", i, err)
		}
	}
	orderToolResults(out)
	if len(system) != 0 {
		out = append([]inputMessage{{Role: "system", Content: jsonString(strings.Join(system, "\n\n"))}}, out...)
	}
	return out, nil
}

// responsesContent reads content given as a string or as an array of parts.
// It returns the joined text, and the content of a chat message, which keeps
// images if they are allowed.
func responsesContent(raw json.RawMessage, images bool) (string, json.RawMessage, error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text, jsonString(text), nil
	}
	var parts []responsesPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", nil, fmt.Errorf("content must be a string or an array of parts: %w", err)
	}
	var joined strings.Builder
	var chat []any
	image := false
	for _, p := range parts {
		switch {
		case p.Type == "input_text" || p.Type == "output_text" || p.Type == "text" || p.Type == "reasoning_text":
		case p.Type == "refusal":
			p.Text = p.Refusal
		case p.Type == "input_image" && images && p.ImageURL != "":
			image = true
			chat = append(chat, map[string]any{"type": "image_url", "image_url": map[string]string{"url": p.ImageURL}})
			continue
		default:
			return "", nil, fmt.Errorf("unsupported content part %q", p.Type)
		}
		joined.WriteString(p.Text)
		chat = append(chat, map[string]string{"type": "text", "text": p.Text})
	}
	if !image {
		return joined.String(), jsonString(joined.String()), nil
	}
	raw, err := json.Marshal(chat)
	return joined.String(), raw, err
}

// responsesFormat writes one reply of the Responses API.
type responsesFormat struct {
	request  responsesRequest
	started  bool
	created  int64
	sequence int
	output   []map[string]any // finished items
	open     string           // type of the open item, or ""
	text     strings.Builder  // text of the open item
}

func (f *responsesFormat) send(w http.ResponseWriter, name string, fields map[string]any) error {
	fields["sequence_number"] = f.sequence
	f.sequence++
	return sendNamedEvent(w, name, fields)
}

// response is the response object with the items finished so far.
func (f *responsesFormat) response(head replyHead, status string) map[string]any {
	if f.created == 0 {
		f.created = time.Now().Unix()
	}
	output := f.output
	if output == nil {
		output = []map[string]any{}
	}
	out := map[string]any{
		"id": fmt.Sprintf("resp_%d_%d", head.created, head.serial), "object": "response", "created_at": f.created,
		"status": status, "error": nil, "incomplete_details": nil, "model": head.model, "output": output,
		"instructions": f.request.Instructions, "max_output_tokens": f.request.MaxOutputTokens,
		"temperature": f.request.Temperature, "top_p": f.request.TopP,
		"parallel_tool_calls":  f.request.ParallelToolCalls == nil || *f.request.ParallelToolCalls,
		"previous_response_id": nil, "store": false, "tool_choice": "auto", "tools": []any{}, "usage": nil,
	}
	if hasJSONValue(f.request.ToolChoice) {
		out["tool_choice"] = f.request.ToolChoice
	}
	if hasJSONValue(f.request.Tools) {
		out["tools"] = f.request.Tools
	}
	return out
}

func (f *responsesFormat) start(w http.ResponseWriter, head replyHead) error {
	if f.started {
		return nil
	}
	f.started = true
	if err := f.send(w, "response.created", map[string]any{"response": f.response(head, "in_progress")}); err != nil {
		return err
	}
	return f.send(w, "response.in_progress", map[string]any{"response": f.response(head, "in_progress")})
}

// itemID is the ID of the item after the finished ones.
func (f *responsesFormat) itemID(head replyHead, kind string) string {
	prefix := map[string]string{"reasoning": "rs", "message": "msg", "function_call": "fc"}[kind]
	return fmt.Sprintf("%s_%d_%d_%d", prefix, head.created, head.serial, len(f.output))
}

// textItem is a reasoning or message item. It has no content if text is nil.
func (f *responsesFormat) textItem(head replyHead, kind, status string, text *string) map[string]any {
	item := map[string]any{"id": f.itemID(head, kind), "type": kind, "status": status, "content": []any{}}
	if text != nil {
		item["content"] = []any{responsesTextPart(kind, *text)}
	}
	if kind == "reasoning" {
		item["summary"] = []any{}
	} else {
		item["role"] = "assistant"
	}
	return item
}

func responsesTextPart(kind, text string) map[string]any {
	if kind == "reasoning" {
		return map[string]any{"type": "reasoning_text", "text": text}
	}
	return map[string]any{"type": "output_text", "text": text, "annotations": []any{}, "logprobs": []any{}}
}

func (f *responsesFormat) callItem(head replyHead, status string, call toolCall, arguments string) map[string]any {
	return map[string]any{"id": f.itemID(head, "function_call"), "type": "function_call", "status": status,
		"call_id": call.ID, "name": call.Function.Name, "arguments": arguments}
}

func (f *responsesFormat) delta(w http.ResponseWriter, head replyHead, m message) error {
	if err := f.start(w, head); err != nil {
		return err
	}
	if err := f.write(w, head, "reasoning", derefString(m.ReasoningContent)); err != nil {
		return err
	}
	if err := f.write(w, head, "message", derefString(m.Content)); err != nil {
		return err
	}
	for _, call := range m.ToolCalls {
		if err := f.closeItem(w, head, "completed"); err != nil {
			return err
		}
		index, id, arguments := len(f.output), f.itemID(head, "function_call"), call.Function.Arguments
		done := f.callItem(head, "completed", call, arguments)
		for _, event := range []struct {
			name   string
			fields map[string]any
		}{
			{"response.output_item.added", map[string]any{"output_index": index, "item": f.callItem(head, "in_progress", call, "")}},
			{"response.function_call_arguments.delta", map[string]any{"output_index": index, "item_id": id, "delta": arguments}},
			{"response.function_call_arguments.done", map[string]any{"output_index": index, "item_id": id, "name": call.Function.Name, "arguments": arguments}},
			{"response.output_item.done", map[string]any{"output_index": index, "item": done}},
		} {
			if err := f.send(w, event.name, event.fields); err != nil {
				return err
			}
		}
		f.output = append(f.output, done)
	}
	return nil
}

// textEvent is the name of the events that carry the text of an item.
func textEvent(kind string) string {
	if kind == "reasoning" {
		return "response.reasoning_text"
	}
	return "response.output_text"
}

// partFields locates the only content part of the open item.
func (f *responsesFormat) partFields(head replyHead, field string, value any) map[string]any {
	return map[string]any{"output_index": len(f.output), "item_id": f.itemID(head, f.open), "content_index": 0, field: value}
}

// write appends text to an item of the given type. It first closes an item of
// another type and opens a new one.
func (f *responsesFormat) write(w http.ResponseWriter, head replyHead, kind, text string) error {
	if text == "" {
		return nil
	}
	if f.open != kind {
		if err := f.closeItem(w, head, "completed"); err != nil {
			return err
		}
		f.open = kind
		if err := f.send(w, "response.output_item.added", map[string]any{"output_index": len(f.output), "item": f.textItem(head, kind, "in_progress", nil)}); err != nil {
			return err
		}
		if err := f.send(w, "response.content_part.added", f.partFields(head, "part", responsesTextPart(kind, ""))); err != nil {
			return err
		}
	}
	f.text.WriteString(text)
	fields := f.partFields(head, "delta", text)
	if kind == "message" {
		fields["logprobs"] = []any{}
	}
	return f.send(w, textEvent(kind)+".delta", fields)
}

func (f *responsesFormat) closeItem(w http.ResponseWriter, head replyHead, status string) error {
	if f.open == "" {
		return nil
	}
	text := f.text.String()
	fields := f.partFields(head, "text", text)
	if f.open == "message" {
		fields["logprobs"] = []any{}
	}
	if err := f.send(w, textEvent(f.open)+".done", fields); err != nil {
		return err
	}
	if err := f.send(w, "response.content_part.done", f.partFields(head, "part", responsesTextPart(f.open, text))); err != nil {
		return err
	}
	item := f.textItem(head, f.open, status, &text)
	if err := f.send(w, "response.output_item.done", map[string]any{"output_index": len(f.output), "item": item}); err != nil {
		return err
	}
	f.output, f.open = append(f.output, item), ""
	f.text.Reset()
	return nil
}

// finished is the final response object.
func (f *responsesFormat) finished(head replyHead, result replyResult) map[string]any {
	status := responsesStatus(result)
	out := f.response(head, status)
	if status == "incomplete" {
		out["incomplete_details"] = map[string]string{"reason": "max_output_tokens"}
	}
	cached := 0
	if d := result.usage.PromptDetails; d != nil {
		cached = d.CachedTokens
	}
	out["usage"] = map[string]any{"input_tokens": result.usage.PromptTokens, "output_tokens": result.usage.CompletionTokens,
		"total_tokens": result.usage.TotalTokens, "input_tokens_details": map[string]int{"cached_tokens": cached}}
	return out
}

func responsesStatus(result replyResult) string {
	if result.finish == "length" {
		return "incomplete"
	}
	return "completed"
}

func (f *responsesFormat) end(w http.ResponseWriter, head replyHead, result replyResult) error {
	if err := f.start(w, head); err != nil {
		return err
	}
	status := responsesStatus(result)
	if err := f.closeItem(w, head, status); err != nil {
		return err
	}
	return f.send(w, "response."+status, map[string]any{"response": f.finished(head, result)})
}

func (f *responsesFormat) whole(w http.ResponseWriter, head replyHead, result replyResult) {
	m, status := result.message, responsesStatus(result)
	thought, content := derefString(m.ReasoningContent), derefString(m.Content)
	if thought != "" {
		reasoningStatus := "completed"
		if content == "" && len(m.ToolCalls) == 0 {
			reasoningStatus = status
		}
		f.output = append(f.output, f.textItem(head, "reasoning", reasoningStatus, &thought))
	}
	if content != "" {
		f.output = append(f.output, f.textItem(head, "message", status, &content))
	}
	for _, call := range m.ToolCalls {
		f.output = append(f.output, f.callItem(head, "completed", call, call.Function.Arguments))
	}
	writeJSON(w, http.StatusOK, f.finished(head, result))
}

func (f *responsesFormat) fail(w http.ResponseWriter, head replyHead, message string) {
	if f.start(w, head) != nil {
		return
	}
	response := f.response(head, "failed")
	response["error"] = map[string]string{"code": "server_error", "message": message}
	_ = f.send(w, "response.failed", map[string]any{"response": response})
}
