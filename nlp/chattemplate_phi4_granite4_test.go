package nlp_test

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// Expected prompts were rendered by Transformers 5.14.1 from the published
// microsoft/Phi-4-mini-instruct and ibm-granite/granite-4.2-3b tokenizers.
func TestPhi4AndGranite4ChatTemplates(t *testing.T) {
	const phiSignature = "<|/tool|> <|assistant|> + '|>' + message['content'] + '<|end|>'"
	// Rendered independently with Jinja from NVIDIA's Nano 4B GGUF.
	const nanoSignature = `<|im_start|> enable_thinking truncate_history_thinking last_user_idx render_extra_keys <function= <think></think> system_message = ""`
	const graniteSignature = "<|im_start|> enable_thinking truncate_history_thinking last_user_idx tool_to_json"
	dialog := []nlp.ChatMessage{
		{Role: "system", Content: "Be precise.\nUse short sentences."},
		{Role: "user", Content: "  Which planet is nearest the Sun?  "},
		{Role: "assistant", Content: "  Mercury.  "},
		{Role: "user", Content: "What's next?"},
	}
	history := []nlp.ChatMessage{
		dialog[1],
		{Role: "assistant", Content: "<think>context</think> Mercury."},
		dialog[3],
	}
	const phiPrompt = "<|system|>Be precise.\nUse short sentences.<|end|><|user|>  Which planet is nearest the Sun?  <|end|><|assistant|>  Mercury.  <|end|><|user|>What's next?<|end|>"
	const granitePrompt = "<|im_start|>system\nBe precise.\nUse short sentences.<|im_end|>\n<|im_start|>user\n  Which planet is nearest the Sun?  <|im_end|>\n<|im_start|>assistant\n<think></think>  Mercury.<|im_end|>\n<|im_start|>user\nWhat's next?<|im_end|>\n<|im_start|>assistant\n"
	const graniteHistory = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n  Which planet is nearest the Sun?  <|im_end|>\n<|im_start|>assistant\n<think></think> Mercury.<|im_end|>\n<|im_start|>user\nWhat's next?<|im_end|>\n<|im_start|>assistant\n<think></think>"
	generate := []nlp.ChatRenderOption{nlp.WithGenerationPrompt()}
	noThinking := []nlp.ChatRenderOption{nlp.WithGenerationPrompt(), nlp.WithThinking(false)}
	for _, tc := range []struct {
		name, signature, family, want string
		messages                      []nlp.ChatMessage
		options                       []nlp.ChatRenderOption
	}{
		{"Phi4-generation", phiSignature, "phi4", phiPrompt + "<|assistant|>", dialog, generate},
		{"Phi4-GGUF-training", phiSignature, "phi4", phiPrompt, dialog, nil},
		{"Phi4-HF-training", phiSignature + " {{ eos_token }}", "phi4", phiPrompt + "<|endoftext|>", dialog, nil},
		{"Nano4B-default", nanoSignature, "nemotron-h", granitePrompt + "<think>\n", dialog, generate},
		{"Nano4B-thinking-off", nanoSignature, "nemotron-h", granitePrompt + "<think></think>", dialog, noThinking},
		{"Nano4B-history", nanoSignature, "nemotron-h", graniteHistory, history, noThinking},
		{"Granite4-default", graniteSignature, "granite4", granitePrompt + "<think>\n", dialog, generate},
		{"Granite4-thinking-off", graniteSignature, "granite4", granitePrompt + "<think></think>", dialog, noThinking},
		{"Granite4-history", graniteSignature, "granite4", graniteHistory, history, noThinking},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tpl, err := nlp.DetectChatTemplate(tc.signature)
			if err != nil {
				t.Fatal(err)
			}
			if tpl.Family() != tc.family {
				t.Fatalf("family = %q, want %q", tpl.Family(), tc.family)
			}
			got, err := tpl.Render(tc.messages, tc.options...)
			if err != nil || got != tc.want {
				t.Fatalf("rendered %q, want %q (%v)", got, tc.want, err)
			}
		})
	}
}
