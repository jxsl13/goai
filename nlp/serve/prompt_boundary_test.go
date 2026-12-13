package serve

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

const fixtureMarker = "[reserved]"

type markerTokenizer struct{ bytesTokenizer }

func (markerTokenizer) ContainsSpecialToken(text string) bool {
	return strings.Contains(text, fixtureMarker)
}

func chatBoundaryBody(t *testing.T, request completionRequest) string {
	t.Helper()
	payload := struct {
		Model    string         `json:"model"`
		Messages []inputMessage `json:"messages"`
		Tools    []functionTool `json:"tools,omitempty"`
	}{request.Model, request.Messages, request.Tools}
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatal(err)
	}
	return string(body)
}

func TestPromptInputBoundary(t *testing.T) {
	for _, family := range []string{"qwen3", "qwen35", "qwen38"} {
		t.Run(family, func(t *testing.T) {
			template, err := nlp.NewChatTemplate(family)
			if err != nil {
				t.Fatal(err)
			}
			admitted := 0
			handler, err := New(Config{
				Model: "local", Context: 4096, Vocabulary: 256, Template: template,
				Tokenizer: markerTokenizer{}, Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
					admitted++
					return &testStream{ids: []int{'o', 'k'}}, nil
				}),
			})
			if err != nil {
				t.Fatal(err)
			}
			normal := completionRequest{Model: "local", Messages: []inputMessage{{Role: "user", Content: json.RawMessage(`"Weather please"`)}}}
			normal.Tools = []functionTool{{Type: "function", Function: functionDefinition{
				Name: "weather", Description: "Look up a forecast.", Parameters: json.RawMessage(`{"type":"object"}`),
			}}}
			toolHistory := func(args string) []inputMessage {
				return []inputMessage{
					normal.Messages[0],
					{Role: "assistant", Content: json.RawMessage("null"), ToolCalls: []toolCall{{
						ID: "local-call", Type: "function", Function: calledFunction{Name: "weather", Arguments: args},
					}}},
					{Role: "tool", ToolCallID: "local-call", Content: json.RawMessage(`"Cloudy"`)},
				}
			}
			for _, tc := range []struct {
				name string
				edit func(*completionRequest)
			}{
				{"message", func(r *completionRequest) { r.Messages[0].Content = json.RawMessage(`"A [reserved] label."`) }},
				{"description", func(r *completionRequest) { r.Tools[0].Function.Description = "A [reserved] label." }},
				{"schema annotation", func(r *completionRequest) {
					r.Tools[0].Function.Parameters = json.RawMessage(`{"type":"object","description":"\u005breserved\u005d"}`)
				}},
				{"argument value", func(r *completionRequest) { r.Messages = toolHistory(`{"label":"\u005breserved\u005d"}`) }},
				{"argument key", func(r *completionRequest) { r.Messages = toolHistory(`{"\u005breserved\u005d":"label"}`) }},
				{"tool result", func(r *completionRequest) {
					r.Messages = toolHistory(`{"label":"Cloudy"}`)
					r.Messages[2].Content = json.RawMessage(`"[reserved]"`)
				}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					req := normal
					req.Messages = append([]inputMessage(nil), normal.Messages...)
					req.Tools = append([]functionTool(nil), normal.Tools...)
					tc.edit(&req)
					rec := post(handler, "/v1/chat/completions", chatBoundaryBody(t, req))
					if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "reserved template marker") {
						t.Fatalf("got status %d: %s", rec.Code, rec.Body.String())
					}
				})
			}
			if admitted != 0 {
				t.Fatalf("engine received %d invalid prompts", admitted)
			}
			normal.Messages = toolHistory(`{"label":"Cloudy"}`)
			rec := post(handler, "/v1/chat/completions", chatBoundaryBody(t, normal))
			if rec.Code != http.StatusOK || admitted != 1 {
				t.Fatalf("valid tool history: got status %d and %d admissions: %s", rec.Code, admitted, rec.Body.String())
			}
		})
	}
}

func TestPromptBoundaryCheckpointVocabulary(t *testing.T) {
	path := os.Getenv("GOAI_QWEN35_GGUF")
	if path == "" {
		t.Skip("set GOAI_QWEN35_GGUF to verify the checkpoint vocabulary")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	template, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	s := server{cfg: Config{Tokenizer: tokenizer}, templateMarkers: template.SpecialTokens()}
	tokens, _ := raw.Metadata["tokenizer.ggml.tokens"].([]any)
	kinds, _ := raw.Metadata["tokenizer.ggml.token_type"].([]any)
	if len(tokens) == 0 || len(kinds) != len(tokens) {
		t.Fatal("checkpoint does not declare per-token types")
	}
	var extra int
	for i, kind := range kinds {
		switch kind {
		case int32(2), int32(3), int32(4):
			text, ok := tokens[i].(string)
			if !ok || text == "" {
				continue
			}
			if !tokenizer.ContainsSpecialToken(text) || !s.containsReservedMarker(text) {
				t.Fatalf("registered token %d is missing from validation", i)
			}
			if !containsTemplateMarker(text, s.templateMarkers) {
				extra++
			}
		}
	}
	if extra == 0 {
		t.Fatal("checkpoint did not exercise the tokenizer-only reserved inventory")
	}
	if s.containsReservedMarker("A normal forecast.") {
		t.Fatal("ordinary content was rejected")
	}
	handler, err := New(Config{
		Model: "local", Context: 1024, Vocabulary: len(tokens), Tokenizer: tokenizer, Template: template,
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			if len(req.Prompt) == 0 {
				t.Error("valid checkpoint chat reached the engine without a prompt")
			}
			return &testStream{ids: tokenizer.Encode("Clear skies.")}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := post(handler, "/v1/chat/completions", `{"model":"local","messages":[{"role":"user","content":"A normal forecast."}]}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("ordinary checkpoint chat: got %d: %s", rec.Code, rec.Body.String())
	}

}

func containsTemplateMarker(text string, markers []string) bool {
	for _, marker := range markers {
		if strings.Contains(text, marker) {
			return true
		}
	}
	return false
}
