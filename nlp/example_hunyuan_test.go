package nlp_test

import (
	"fmt"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func ExampleChatTemplateFromGGUF_hunyuanTranslation() {
	raw, err := gguf.OpenRawModel("Hy-MT3-1.8B-Q4_K_M.gguf")
	if err != nil {
		panic(err)
	}
	defer raw.Close()
	template, err := nlp.ChatTemplateFromGGUF(raw.Metadata)
	if err != nil {
		panic(err)
	}
	messages := []nlp.ChatMessage{{Role: "user", Content: "Translate into English and return only the translation.\n\n雪が降っています。"}}
	text, err := template.Render(messages, nlp.WithGenerationPrompt())
	if err != nil {
		panic(err)
	}
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		panic(err)
	}
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		panic(err)
	}
	defer model.Close()
	eos, ok := raw.Metadata["tokenizer.ggml.eos_token_id"].(uint32)
	if !ok {
		panic("model metadata has no EOS token ID")
	}
	prompt := tokenizer.EncodeSpecial(text)
	out, err := model.Generate(prompt, 64, nlp.Greedy(), nlp.WithEOS(int(eos)))
	if err != nil {
		panic(err)
	}
	generated := out[len(prompt):]
	if len(generated) > 0 && generated[len(generated)-1] == int(eos) {
		generated = generated[:len(generated)-1]
	}
	fmt.Println(tokenizer.Decode(generated))
}
