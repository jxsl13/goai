package nlp_test

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/jxsl13/goai/nlp"
)

// Render a conversation for a ChatML-family model (Qwen class) ready for generation:
// the WithGenerationPrompt option ends the prompt with the assistant opener.
func ExampleChatTemplate() {
	tpl, err := nlp.NewChatTemplate("chatml")
	if err != nil {
		panic(err)
	}
	prompt, err := tpl.Render([]nlp.ChatMessage{
		{Role: "system", Content: "Answer briefly."},
		{Role: "user", Content: "2+2?"},
	}, nlp.WithGenerationPrompt())
	if err != nil {
		panic(err)
	}
	fmt.Printf("%q\n", prompt)
	// Output: "<|im_start|>system\nAnswer briefly.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n"
}

// Families without a system role (mistral, gemma) fold a leading system message into
// the first user turn; WithoutBOS drops the rendered "<s>" when the tokenizer adds the
// BOS token itself.
func ExampleChatTemplate_Render() {
	tpl, err := nlp.NewChatTemplate("mistral")
	if err != nil {
		panic(err)
	}
	prompt, err := tpl.Render([]nlp.ChatMessage{
		{Role: "system", Content: "Answer briefly."},
		{Role: "user", Content: "2+2?"},
	}, nlp.WithGenerationPrompt(), nlp.WithoutBOS())
	if err != nil {
		panic(err)
	}
	fmt.Printf("%q\n", prompt)
	// Output: "[INST] Answer briefly.\n\n2+2? [/INST]"
}

// DetectChatTemplate maps GGUF Jinja template source onto a native renderer; Family
// names the detected family.
func ExampleDetectChatTemplate() {
	jinja := `{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n'}}{% endfor %}`
	tpl, err := nlp.DetectChatTemplate(jinja)
	if err != nil {
		panic(err)
	}
	fmt.Println(tpl.Family())
	// Output: chatml
}

// ExampleChatTemplateFromGGUF reads the template straight from a GGUF file's metadata
// map (gguf.File.Metadata).
func ExampleChatTemplateFromGGUF() {
	metadata := map[string]any{ // as returned in gguf.File.Metadata
		"tokenizer.chat_template": `{{ '<start_of_turn>' + role + '\n' }}`,
	}
	tpl, err := nlp.ChatTemplateFromGGUF(metadata)
	if err != nil {
		panic(err)
	}
	fmt.Println(tpl.Family())
	// Output: gemma
}

// NewChatTemplate accepts known family names and rejects unknown names.
func ExampleNewChatTemplate() {
	tpl, err := nlp.NewChatTemplate("llama3")
	if err != nil {
		panic(err)
	}
	fmt.Println(tpl.Family())
	_, err = nlp.NewChatTemplate("alpaca")
	fmt.Println(err != nil)
	// Output:
	// llama3
	// true
}

func ExampleChatToolCall() {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		panic(err)
	}
	prompt, err := tpl.Render([]nlp.ChatMessage{
		{Role: "user", Content: "What's the forecast for Köln?"},
		{Role: "assistant", ToolCalls: []nlp.ChatToolCall{
			{Name: "weather", Arguments: json.RawMessage(`{"city":"Köln"}`)},
		}},
		{Role: "tool", Content: "Sunny."},
	}, nlp.WithGenerationPrompt(), nlp.WithThinking(false))
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(prompt, "<parameter=city>\nKöln\n</parameter>"))
	fmt.Println(strings.HasSuffix(prompt, "<|im_start|>assistant\n<think>\n\n</think>\n\n"))
	// Output:
	// true
	// true
}

func ExampleChatTemplate_SupportsThinking() {
	for _, family := range []string{"qwen35", "llama3"} {
		template, err := nlp.NewChatTemplate(family)
		if err != nil {
			panic(err)
		}
		fmt.Println(template.Family(), template.SupportsThinking())
	}
	// Output:
	// qwen35 true
	// llama3 false
}

// ReasoningTags reports the markers around a thinking block in generated text,
// so a server can move the thoughts out of the visible answer.
func ExampleChatTemplate_ReasoningTags() {
	qwen, _ := nlp.NewChatTemplate("qwen3")
	open, close, ok := qwen.ReasoningTags()
	fmt.Println(open, close, ok)
	llama, _ := nlp.NewChatTemplate("llama3")
	_, _, ok = llama.ReasoningTags()
	fmt.Println(ok)
	// Output:
	// <think> </think> true
	// false
}

// WithReasoningEffort selects one of the Qwen3.8 template's effort levels.
func ExampleWithReasoningEffort() {
	tpl, _ := nlp.NewChatTemplate("qwen38")
	prompt, err := tpl.Render([]nlp.ChatMessage{{Role: "user", Content: "Hi"}},
		nlp.WithGenerationPrompt(), nlp.WithReasoningEffort("low"))
	if err != nil {
		panic(err)
	}
	fmt.Println(strings.Contains(prompt, "Reasoning effort is set to low."))
	_, err = tpl.Render([]nlp.ChatMessage{{Role: "user", Content: "Hi"}}, nlp.WithReasoningEffort("max"))
	fmt.Println(err != nil)
	// Output:
	// true
	// true
}

// WithContinueFinalMessage ends the prompt inside a final assistant message,
// so the model continues it instead of starting a new reply.
func ExampleWithContinueFinalMessage() {
	tpl, _ := nlp.NewChatTemplate("chatml")
	prompt, err := tpl.Render([]nlp.ChatMessage{
		{Role: "user", Content: "Count to five."},
		{Role: "assistant", Content: "one, two,"},
	}, nlp.WithContinueFinalMessage())
	if err != nil {
		panic(err)
	}
	fmt.Printf("%q\n", prompt)
	// Output: "<|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\none, two,"
}

// WithPreserveReasoning keeps an earlier turn's reasoning that Granite 4.2
// drops by default.
func ExampleWithPreserveReasoning() {
	tpl, _ := nlp.NewChatTemplate("granite4")
	history := []nlp.ChatMessage{
		{Role: "user", Content: "First?"},
		{Role: "assistant", Content: "One.", ReasoningContent: new("Think one.")},
		{Role: "user", Content: "Second?"},
	}
	dropped, _ := tpl.Render(history)
	kept, _ := tpl.Render(history, nlp.WithPreserveReasoning(true))
	fmt.Println(strings.Contains(dropped, "Think one."), strings.Contains(kept, "Think one."))
	// Output: false true
}

// PreservedTokens lists the markers a reply parser needs, which a server
// keeps even when it hides other control tokens.
func ExampleChatTemplate_PreservedTokens() {
	tpl, _ := nlp.NewChatTemplate("qwen35")
	fmt.Println(tpl.PreservedTokens())
	// Output: [<think> </think> <tool_call> </tool_call>]
}
