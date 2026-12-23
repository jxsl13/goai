package nlp_test

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// The goldens are llama-server's prompts for a conversation that ends with an
// assistant message, which it prefills by default, for seven local GGUFs.
// /apply-template omits the BOS text, which the tokenizer adds. For the
// LFM2.5 Instruct template llama-server's generic parser inserts an empty
// <think></think> that the Jinja template itself never renders; the renderer
// follows the template there.
func TestContinueFinalMessageMatchesLlamaServer(t *testing.T) {
	var golden struct {
		Cases []struct {
			Name, Family string
			Thinking     bool
			Messages     []nlp.ChatMessage
			Prompt       string
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/prefill.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			tpl, err := nlp.NewChatTemplate(tc.Family)
			if err != nil {
				t.Fatal(err)
			}
			opts := []nlp.ChatRenderOption{nlp.WithContinueFinalMessage(), nlp.WithoutBOS()}
			if tc.Thinking && tpl.SupportsThinking() {
				opts = append(opts, nlp.WithThinking(true))
			}
			got, err := tpl.Render(tc.Messages, opts...)
			if err != nil {
				t.Fatal(err)
			}
			want := tc.Prompt
			if tc.Family == "lfm2" {
				want = strings.Replace(want, "<|im_start|>assistant\n<think></think>", "<|im_start|>assistant\n", 1)
			}
			if got != want {
				t.Errorf("\n got %q\nwant %q", got, want)
			}
		})
	}
}

func TestContinueFinalMessageErrorsAndReasoning(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen3")
	if err != nil {
		t.Fatal(err)
	}
	user := nlp.ChatMessage{Role: "user", Content: "Hi"}
	thought := "Plan the greeting."
	got, err := tpl.Render([]nlp.ChatMessage{user, {Role: "assistant", ReasoningContent: &thought}}, nlp.WithContinueFinalMessage())
	if err != nil || !strings.HasSuffix(got, "<|im_start|>assistant\n<think>\nPlan the greeting.") {
		t.Fatalf("reasoning continuation = %q, %v", got, err)
	}
	for name, messages := range map[string][]nlp.ChatMessage{
		"no messages":   nil,
		"final user":    {user},
		"tool calls":    {user, {Role: "assistant", ToolCalls: []nlp.ChatToolCall{{Name: "f", Arguments: json.RawMessage(`{}`)}}}},
		"marker in use": {{Role: "user", Content: "a\x00goai:continue\x00b"}, {Role: "assistant", Content: "x"}},
	} {
		if _, err := tpl.Render(messages, nlp.WithContinueFinalMessage()); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := tpl.Render([]nlp.ChatMessage{user, {Role: "assistant", Content: "x"}}, nlp.WithContinueFinalMessage(), nlp.WithGenerationPrompt()); err == nil {
		t.Error("accepted continuation with a generation prompt")
	}
}
