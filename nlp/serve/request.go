package serve

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"slices"
	"strings"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

const maxRequestBytes = 1 << 20

func readJSONRequest[T any](w http.ResponseWriter, r *http.Request) (T, error) {
	var zero T
	var req *T
	if r.Body == nil {
		return zero, fmt.Errorf("missing request body")
	}
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxRequestBytes))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		return zero, err
	}
	if req == nil {
		return zero, fmt.Errorf("request body must be a JSON object")
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return zero, fmt.Errorf("request body must contain one JSON object")
	}
	return *req, nil
}

type generationRequest struct {
	batch gpu.BatchRequest
	stops []string
	tools []json.RawMessage
}

var errContext = errors.New("context length exceeded")

func (s *server) prepare(req completionRequest, chat bool) (generationRequest, error) {
	var out generationRequest
	if req.N != nil && *req.N != 1 {
		return out, fmt.Errorf("n must be 1")
	}
	if req.StreamOptions != nil && !req.Stream {
		return out, fmt.Errorf("stream_options requires stream=true")
	}
	if len(req.Logprobs) != 0 && string(req.Logprobs) != "null" && (string(req.Logprobs) != "false" || !chat) {
		return out, fmt.Errorf("logprobs is unsupported")
	}
	if f := req.ResponseFormat; f != nil {
		if !chat || (f.Type != "text" && f.Type != "json_object" && f.Type != "json_schema") {
			return out, fmt.Errorf("response_format supports text, json_object and json_schema on chat completions")
		}
		if f.Type == "json_schema" {
			if f.JSONSchema == nil || !validToolName(f.JSONSchema.Name) || !jsonObject(f.JSONSchema.Schema) {
				return out, fmt.Errorf("json_schema requires a valid name and schema object")
			}
			if err := schemaGrammarInput(f.JSONSchema.Schema); err != nil {
				return out, err
			}
		} else if f.JSONSchema != nil {
			return out, fmt.Errorf("json_schema requires response_format type json_schema")
		}
	}
	var err error
	out.stops, err = parseStops(req.Stop)
	if err != nil {
		return out, err
	}
	var prompt []int
	if chat {
		if len(req.Prompt) != 0 {
			return out, fmt.Errorf("chat completions require messages")
		}
		prompt, out.tools, err = s.chatPrompt(req)
	} else {
		if len(req.Messages) != 0 || len(req.Tools) != 0 || req.ToolChoice != nil || req.MaxCompletionTokens != nil {
			return out, fmt.Errorf("chat parameters are unsupported on /v1/completions")
		}
		prompt, err = s.textPrompt(req.Prompt)
	}
	if err != nil {
		return out, err
	}
	if s.cfg.BOS != nil && (chat || req.Prompt[0] == '"') && (len(prompt) == 0 || prompt[0] != *s.cfg.BOS) {
		prompt = append([]int{*s.cfg.BOS}, prompt...)
	}
	if len(prompt) == 0 {
		return out, fmt.Errorf("prompt must contain at least one token")
	}
	for _, token := range prompt {
		if token < 0 || token >= s.cfg.Vocabulary {
			return out, fmt.Errorf("prompt token %d is outside the vocabulary", token)
		}
	}
	remaining := s.cfg.Context - len(prompt)
	if remaining <= 0 {
		return out, fmt.Errorf("%w: %d prompt tokens for context %d", errContext, len(prompt), s.cfg.Context)
	}
	if req.MaxTokens != nil && req.MaxCompletionTokens != nil {
		return out, fmt.Errorf("set only one of max_tokens and max_completion_tokens")
	}
	maxNew := min(256, remaining)
	budget := req.MaxTokens
	if budget == nil {
		budget = req.MaxCompletionTokens
	}
	if budget != nil {
		if *budget <= 0 {
			return out, fmt.Errorf("maximum generated tokens must be positive")
		}
		if *budget > remaining {
			return out, fmt.Errorf("%w: %d prompt tokens and %d output tokens for context %d", errContext, len(prompt), *budget, s.cfg.Context)
		}
		maxNew = *budget
	}
	sampler, err := makeSampler(req)
	if err != nil {
		return out, err
	}
	if req.ResponseFormat != nil && req.ResponseFormat.Type != "text" {
		if len(out.tools) != 0 {
			return out, fmt.Errorf("structured output is unsupported with active tools")
		}
		sampler, err = s.jsonSampler(sampler, req.ResponseFormat.JSONSchema)
		if err != nil {
			return out, err
		}
	}
	for id, bias := range req.LogitBias {
		if id < 0 || id >= s.cfg.Vocabulary || !(bias >= -100 && bias <= 100) {
			return out, fmt.Errorf("invalid logit_bias for token %d", id)
		}
	}
	out.batch = gpu.BatchRequest{Prompt: prompt, MaxNew: maxNew, Sampler: sampler, LogitBias: req.LogitBias, Options: []nlp.GenerateOption{nlp.WithEOS(s.cfg.EOS...)}}
	out.batch.DisableSpeculation = req.Speculative != nil && !*req.Speculative
	return out, nil
}

func (s *server) jsonSampler(inner nlp.TokenSampler, schema *schemaSpec) (nlp.TokenSampler, error) {
	if len(s.cfg.EOS) == 0 {
		return nil, fmt.Errorf("structured output requires a model EOS token")
	}
	s.vocabOnce.Do(func() {
		s.jsonVocabulary = make([]string, s.cfg.Vocabulary)
		for id := range s.jsonVocabulary {
			text := s.cfg.Tokenizer.Decode([]int{id})
			if text == "" || slices.Contains(s.cfg.EOS, id) {
				// JSON never admits a raw NUL. The guide handles one EOS
				// explicitly and excludes empty pieces and other EOS tokens.
				text = "\x00"
			}
			s.jsonVocabulary[id] = text
		}
		s.jsonGuide, s.jsonGuideErr = nlp.NewJSONObjectGuide(s.jsonVocabulary)
	})
	var guide *nlp.GrammarGuide
	var err error
	if schema == nil {
		guide, err = s.jsonGuide, s.jsonGuideErr
	} else {
		grammar, compileErr := nlp.JSONSchemaToGrammar(schema.Schema)
		if compileErr != nil {
			return nil, compileErr
		}
		guide, err = nlp.NewGrammarGuide(grammar, s.jsonVocabulary)
	}
	if err != nil {
		return nil, err
	}
	return guide.Sampler(inner, s.cfg.EOS[0]), nil
}

func (s *server) textPrompt(raw json.RawMessage) ([]int, error) {
	var text string
	switch {
	case len(raw) > 0 && raw[0] == '"' && json.Unmarshal(raw, &text) == nil:
		return s.cfg.Tokenizer.Encode(text), nil
	case len(raw) > 0 && raw[0] == '[':
		var ids []int
		if err := json.Unmarshal(raw, &ids); err == nil && len(ids) > 0 {
			return ids, nil
		}
	}
	return nil, fmt.Errorf("prompt must be a string or a single token array")
}

func parseStops(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var list []string
	if raw[0] == '"' {
		var stop string
		if err := json.Unmarshal(raw, &stop); err != nil {
			return nil, err
		}
		list = []string{stop}
	} else if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("stop must be a string or an array of strings")
	}
	if len(list) > 4 || slices.Contains(list, "") {
		return nil, fmt.Errorf("stop accepts at most four nonempty strings")
	}
	return list, nil
}

func makeSampler(req completionRequest) (nlp.TokenSampler, error) {
	var opts []nlp.SamplerOption
	if req.TopK != nil {
		if *req.TopK < 0 {
			return nil, fmt.Errorf("top_k must be nonnegative")
		}
		opts = append(opts, nlp.WithTopK(*req.TopK))
	}
	for _, f := range []struct {
		name      string
		value     *float64
		low, high float64
		option    func(float64) nlp.SamplerOption
	}{
		{"temperature", req.Temperature, 0, 2, nlp.WithTemperature},
		{"top_p", req.TopP, 0, 1, nlp.WithTopP},
		{"min_p", req.MinP, 0, 1, nlp.WithMinP},
		{"frequency_penalty", req.FrequencyPenalty, -2, 2, nlp.WithFrequencyPenalty},
		{"presence_penalty", req.PresencePenalty, -2, 2, nlp.WithPresencePenalty},
	} {
		if f.value != nil {
			if *f.value < f.low || *f.value > f.high {
				return nil, fmt.Errorf("%s must be in [%g,%g]", f.name, f.low, f.high)
			}
			opts = append(opts, f.option(*f.value))
		}
	}
	seed := rand.Uint64()
	if req.Seed != nil {
		seed = uint64(*req.Seed)
	}
	return nlp.NewSampler(seed, opts...), nil
}

func (s *server) chatPrompt(req completionRequest) ([]int, []json.RawMessage, error) {
	tpl := s.cfg.Template
	if tpl == nil {
		return nil, nil, fmt.Errorf("chat requires a model template; set --chat-template FAMILY")
	}
	if len(req.Messages) == 0 {
		return nil, nil, fmt.Errorf("chat requires nonempty messages")
	}
	if req.ToolChoice != nil && *req.ToolChoice != "auto" && *req.ToolChoice != "none" {
		return nil, nil, fmt.Errorf("tool_choice supports only auto and none")
	}
	family := tpl.Family()
	qwenTools := family == "qwen3" || family == "qwen35" || family == "qwen38"
	if len(req.Tools) != 0 && !qwenTools {
		return nil, nil, fmt.Errorf("tools are unsupported by the %s template", family)
	}
	var tools []json.RawMessage
	declared := make(map[string]bool)
	for _, tool := range req.Tools {
		f := tool.Function
		if tool.Type != "function" || !validToolName(f.Name) || declared[f.Name] ||
			(f.Strict != nil && *f.Strict) || (len(f.Parameters) > 0 && !jsonObject(f.Parameters)) {
			return nil, nil, fmt.Errorf("invalid or unsupported function declaration %q", f.Name)
		}
		declared[f.Name] = true
		if s.containsReservedMarker(f.Name) || s.containsReservedMarker(f.Description) ||
			jsonContainsMarker(f.Parameters, s.containsReservedMarker) {
			return nil, nil, fmt.Errorf("tool declaration contains a reserved template marker")
		}
		raw, err := json.Marshal(tool)
		if err != nil {
			return nil, nil, err
		}
		tools = append(tools, raw)
	}
	messages := make([]nlp.ChatMessage, len(req.Messages))
	pending := make(map[string]bool)
	var order []string
	for i, m := range req.Messages {
		content, err := messageText(m.Content)
		if err != nil {
			return nil, nil, fmt.Errorf("message %d content: %w", i, err)
		}
		if s.containsReservedMarker(content) {
			return nil, nil, fmt.Errorf("message %d contains a reserved template marker", i)
		}
		if len(pending) > 0 && m.Role != "tool" {
			return nil, nil, fmt.Errorf("message %d must follow pending tool calls with tool results", i)
		}
		if (m.Role != "assistant" && len(m.ToolCalls) != 0) || (m.Role != "tool" && m.ToolCallID != "") {
			return nil, nil, fmt.Errorf("message %d has inconsistent tool fields", i)
		}
		role := m.Role
		if i == 0 && role == "developer" {
			role = "system"
		}
		messages[i] = nlp.ChatMessage{Role: role, Content: content}
		if m.Role == "tool" {
			if len(order) == 0 || m.ToolCallID != order[0] {
				return nil, nil, fmt.Errorf("message %d must follow tool call order", i)
			}
			delete(pending, m.ToolCallID)
			order = order[1:]
		}
		for _, call := range m.ToolCalls {
			a := json.RawMessage(call.Function.Arguments)
			if !qwenTools || call.Type != "function" || call.ID == "" || pending[call.ID] ||
				!validToolName(call.Function.Name) || !jsonObject(a) {
				return nil, nil, fmt.Errorf("message %d contains an invalid tool call", i)
			}
			if s.containsReservedMarker(call.Function.Name) || jsonContainsMarker(a, s.containsReservedMarker) {
				return nil, nil, fmt.Errorf("message %d tool call contains a reserved template marker", i)
			}
			pending[call.ID] = true
			order = append(order, call.ID)
			messages[i].ToolCalls = append(messages[i].ToolCalls, nlp.ChatToolCall{Name: call.Function.Name, Arguments: a})
		}
	}
	if len(pending) != 0 {
		return nil, nil, fmt.Errorf("missing tool results")
	}
	if req.ToolChoice != nil && *req.ToolChoice == "none" {
		tools = nil
	}
	text, err := tpl.Render(messages, nlp.WithGenerationPrompt(), nlp.WithThinking(false), nlp.WithChatTools(tools...))
	if err != nil {
		return nil, nil, err
	}
	return s.cfg.Tokenizer.EncodeSpecial(text), tools, nil
}

func messageText(raw json.RawMessage) (string, error) {
	var text string
	if len(raw) == 0 {
		return text, nil
	}
	if raw[0] != '[' {
		if err := json.Unmarshal(raw, &text); err != nil {
			return "", fmt.Errorf("expected text")
		}
		return text, nil
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&parts); err != nil {
		return "", fmt.Errorf("expected text parts: %w", err)
	}
	var joined strings.Builder
	for _, part := range parts {
		if part.Type != "text" || part.Text == nil {
			return "", fmt.Errorf("only text parts are supported")
		}
		joined.WriteString(*part.Text)
	}
	return joined.String(), nil
}

func jsonObject(raw []byte) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) > 0 && raw[0] == '{' && json.Valid(raw)
}

func validToolName(name string) bool {
	if len(name) == 0 || len(name) > 64 {
		return false
	}
	for _, c := range name {
		if !(c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

func (s *server) containsReservedMarker(text string) bool {
	if s.cfg.Tokenizer.ContainsSpecialToken(text) {
		return true
	}
	for _, marker := range s.templateMarkers {
		if strings.Contains(text, marker) {
			return true
		}
	}
	return false
}

func jsonContainsMarker(raw []byte, contains func(string) bool) bool {
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	for {
		value, err := decoder.Token()
		if err != nil {
			return err != io.EOF
		}
		if text, ok := value.(string); ok && contains(text) {
			return true
		}
	}
}
