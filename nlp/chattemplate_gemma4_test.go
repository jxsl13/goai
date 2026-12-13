package nlp_test

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// Expected strings are renders of the Jinja template shared by the 12B and 26B checkpoints.
func TestGemma4ChatTemplate(t *testing.T) {
	tpl, err := nlp.DetectChatTemplate("<|turn> <|channel> <|think|> continue_same_model_turn")
	if err != nil || tpl.Family() != "gemma4" {
		t.Fatalf("Gemma 4 detection: %v, %v", tpl, err)
	}
	for _, tc := range []struct {
		name string
		msgs []nlp.ChatMessage
		opts []nlp.ChatRenderOption
		want string
	}{
		{
			name: "default",
			msgs: []nlp.ChatMessage{{Role: "user", Content: " Write Go. "}},
			want: "<bos><|turn>user\nWrite Go.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
		},
		{
			name: "system and thinking",
			msgs: []nlp.ChatMessage{{Role: "system", Content: " Be terse. "}, {Role: "user", Content: " Write Go. "}},
			opts: []nlp.ChatRenderOption{nlp.WithThinking(true)},
			want: "<bos><|turn>system\n<|think|>\nBe terse.<turn|>\n<|turn>user\nWrite Go.<turn|>\n<|turn>model\n",
		},
		{
			name: "reasoning and continuation",
			msgs: []nlp.ChatMessage{
				{Role: "user", Content: " First "},
				{Role: "assistant", Content: " <|channel>thought\nold<channel|> Okay. ", ReasoningContent: new("drop")},
				{Role: "user", Content: " Followup "},
				{Role: "assistant", Content: "One ", ReasoningContent: new("keep")},
				{Role: "assistant", Content: " Two "},
			},
			opts: []nlp.ChatRenderOption{nlp.WithoutBOS()},
			want: "<|turn>user\nFirst<turn|>\n<|turn>model\nOkay.<turn|>\n<|turn>user\nFollowup<turn|>\n<|turn>model\n<|channel>thought\nkeep\n<channel|>OneTwo<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tpl.Render(tc.msgs, append(tc.opts, nlp.WithGenerationPrompt())...)
			if err != nil || got != tc.want {
				t.Fatalf("Render = %q, %v\nwant %q", got, err, tc.want)
			}
		})
	}
}
