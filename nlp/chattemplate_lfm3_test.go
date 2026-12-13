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

func TestLFM2MoEChatTemplate(t *testing.T) {
	template, err := nlp.DetectChatTemplate("preserve_thinking last_user_index CONTINUE_FINAL_MESSAGE_TAG <|im_start|>")
	if err != nil || template.Family() != "lfm2moe" {
		t.Fatalf("Liquid MoE template: %v, %v", template, err)
	}
	dialog := []nlp.ChatMessage{
		{Role: "system", Content: "Be concise."},
		{Role: "user", Content: "First"},
		{Role: "assistant", Content: "<think>old</think> Keep"},
		{Role: "user", Content: "Next"},
	}
	want := "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nFirst<|im_end|>\n<|im_start|>assistant\nKeep<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>"
	got, err := template.Render(dialog, nlp.WithGenerationPrompt())
	if err != nil || got != want {
		t.Fatalf("rendered %q, want %q (%v)", got, want, err)
	}
}
