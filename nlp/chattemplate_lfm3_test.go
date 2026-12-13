package nlp_test

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestLFM3ChatTemplate(t *testing.T) {
	template, err := nlp.DetectChatTemplate("preserve_thinking last_user_index enable_thinking <|im_start|>")
	if err != nil || template.Family() != "lfm3" {
		t.Fatalf("Liquid template: %v, %v", template, err)
	}
	dialog := []nlp.ChatMessage{
		{Role: "system"},
		{Role: "user", Content: "First"},
		{Role: "assistant", Content: "<think>old</think> Keep"},
		{Role: "user", Content: "Next"},
	}
	base := "<|startoftext|><|im_start|>user\nFirst<|im_end|>\n<|im_start|>assistant\n<think></think>Keep<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n"
	for _, tc := range []struct {
		options []nlp.ChatRenderOption
		want    string
	}{
		{[]nlp.ChatRenderOption{nlp.WithGenerationPrompt()}, base + "<think>"},
		{[]nlp.ChatRenderOption{nlp.WithGenerationPrompt(), nlp.WithThinking(false)}, base + "<think></think>"},
	} {
		got, err := template.Render(dialog, tc.options...)
		if err != nil || got != tc.want {
			t.Fatalf("rendered %q, want %q (%v)", got, tc.want, err)
		}
	}
}
