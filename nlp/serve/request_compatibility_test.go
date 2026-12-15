package serve

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestSingleModelRequestNames(t *testing.T) {
	for _, strict := range []bool{false, true} {
		h, err := New(Config{
			Model: "qwen", Aliases: []string{"alias"}, AllowAnyModelName: !strict,
			Context: 128, Vocabulary: 256, Tokenizer: bytesTokenizer{}, Engine: staticEngine("reply"),
		})
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"qwen", "alias", "gpt-4o-mini"} {
			w := post(h, "/v1/completions", fmt.Sprintf(`{"model":%q,"prompt":"hello"}`, name))
			if strict && name == "gpt-4o-mini" {
				if w.Code != 404 || !strings.Contains(w.Body.String(), "model_not_found") {
					t.Fatalf("strict model name returned %d: %s", w.Code, w.Body)
				}
			} else if out := decodeReply(t, w); out.Model != "qwen" {
				t.Fatalf("model %q returned %q", name, out.Model)
			}
		}
	}
}

func TestChatRequestMetadataAndThinking(t *testing.T) {
	const prefix = `{"model":"qwen","messages":[{"role":"user","content":"Hello"}]`
	const off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
	const on = "<|im_start|>assistant\n<think>\n"
	var baseline string
	for _, tc := range []struct {
		name, fields, suffix string
		penalty              float64
	}{
		{"default", "", off, 0},
		{"metadata", `,"user":"u","store":false,"metadata":{"trace":"test"},"service_tier":"auto","prompt_cache_key":"key","safety_identifier":"sid","cache_prompt":true,"parallel_tool_calls":true,"modalities":["text"]`, off, 0},
		{"kwargs", `,"chat_template_kwargs":{"enable_thinking":true}`, on, 0},
		{"effort", `,"reasoning_effort":"low","repeat_penalty":1.1`, on, 1.1},
		{"effort-none", `,"reasoning_effort":"minimal"`, off, 0},
		{"explicit-thinking", `,"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}`, off, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
				prompt := (bytesTokenizer{}).Decode(req.Prompt)
				if !strings.HasSuffix(prompt, tc.suffix) {
					t.Fatalf("prompt = %q, want suffix %q", prompt, tc.suffix)
				}
				if tc.name == "default" {
					baseline = prompt
				}
				if tc.name == "metadata" && prompt != baseline {
					t.Fatalf("metadata changed the prompt: %q, baseline %q", prompt, baseline)
				}
				if sampler := req.Sampler.(*nlp.Sampler); sampler.RepeatPenalty != tc.penalty {
					t.Fatalf("repetition penalty = %g, want %g", sampler.RepeatPenalty, tc.penalty)
				}
				output := "reply"
				if tc.suffix == on {
					output = "Greet.\n</think>\n\nreply"
				}
				return &testStream{ids: (bytesTokenizer{}).Encode(output)}, nil
			}))
			w := post(h, "/v1/chat/completions", prefix+tc.fields+"}")
			out := decodeReply(t, w)
			msg := out.Choices[0].Message
			wantThought := tc.suffix == on
			if *msg.Content != "reply" || (msg.ReasoningContent != nil) != wantThought ||
				(wantThought && *msg.ReasoningContent != "Greet.\n") {
				t.Fatalf("unexpected reply: %s", w.Body)
			}
		})
	}
}

func TestChatRequestUnsupportedControls(t *testing.T) {
	h := newTestHandler(t, staticEngine("unused"))
	const prefix = `{"model":"qwen","messages":[{"role":"user","content":"Hello"}],`
	for fields, want := range map[string]string{
		`"usr":"typo"`:             `unknown field \"usr\"`,
		`"tool_choice":"required"`: "tool_choice required is unsupported",
		`"tool_choice":{"type":"function","function":{"name":"f"}}`: "named function tool_choice is unsupported",
		`"logprobs":true`:                          "logprobs are not supported by this engine",
		`"chat_template_kwargs":{"thinking":true}`: `unknown field \"thinking\"`,
		`"modalities":["audio"]`:                   "modalities only supports",
	} {
		w := post(h, "/v1/chat/completions", prefix+fields+"}")
		if w.Code != 400 || !strings.Contains(w.Body.String(), want) {
			t.Fatalf("field %s returned %d: %s", fields, w.Code, w.Body)
		}
	}
}

func TestParallelToolCallsLimit(t *testing.T) {
	tools := `"tools":[{"type":"function","function":{"name":"first"}},{"type":"function","function":{"name":"second"}}]`
	answer := "<tool_call>\n<function=first>\n</function>\n</tool_call>\n<tool_call>\n<function=second>\n</function>\n</tool_call>"
	h := newTestHandler(t, staticEngine(answer))
	for _, parallel := range []bool{true, false} {
		for _, stream := range []bool{true, false} {
			body := fmt.Sprintf(`{"model":"qwen","messages":[{"role":"user","content":"Use tools"}],"parallel_tool_calls":%t,"stream":%t,%s}`, parallel, stream, tools)
			w := post(h, "/v1/chat/completions", body)
			for name, want := range map[string]bool{"first": true, "second": parallel} {
				if w.Code != 200 || strings.Contains(w.Body.String(), `"name":"`+name+`"`) != want {
					t.Fatalf("parallel=%t stream=%t returned %d: %s", parallel, stream, w.Code, w.Body)
				}
			}
		}
	}
}

func TestChatThinkingDefaultAndRequestOverrides(t *testing.T) {
	template, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, fields string
		configured   bool
		wantThinking bool
	}{
		{"on", "", true, true},
		{"off", "", false, false},
		{"explicit effort wins", `,"reasoning_effort":"none"`, true, false},
		{"template kwargs win", `,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}`, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h, err := New(Config{
				Model: "qwen", Context: 2048, Vocabulary: 256,
				Template: template, Tokenizer: bytesTokenizer{},
				Generation: GenerationDefaults{EnableThinking: &tc.configured},
				Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
					prompt := (bytesTokenizer{}).Decode(req.Prompt)
					thinking := strings.HasSuffix(prompt, "<|im_start|>assistant\n<think>\n")
					if thinking != tc.wantThinking {
						t.Fatalf("prompt = %q, want thinking %t", prompt, tc.wantThinking)
					}
					return &testStream{ids: (bytesTokenizer{}).Encode("reply")}, nil
				}),
			})
			if err != nil {
				t.Fatal(err)
			}
			body := `{"model":"qwen","messages":[{"role":"user","content":"Hello"}]` + tc.fields + "}"
			decodeReply(t, post(h, "/v1/chat/completions", body))
		})
	}
}

func TestAdaptivePRequestFieldsAccepted(t *testing.T) {
	h := newTestHandler(t, staticEngine("reply"))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"adaptive_target":0.3,"adaptive_decay":0.9}`)
	if out := decodeReply(t, w); *out.Choices[0].Message.Content != "reply" {
		t.Fatalf("unexpected reply: %s", w.Body)
	}
}
