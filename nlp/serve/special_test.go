package serve

import (
	"context"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// controlTokenizer is bytesTokenizer with control tokens above the bytes:
// a chat marker and a tool-call marker the Qwen parser needs.
type controlTokenizer struct{ bytesTokenizer }

var controlMarkers = map[int]string{300: "<|im_start|>", 301: "<tool_call>", 302: "<|fim_prefix|>"}

func (controlTokenizer) Decode(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		if m, ok := controlMarkers[id]; ok {
			b.WriteString(m)
		} else {
			b.WriteByte(byte(id))
		}
	}
	return b.String()
}

func (controlTokenizer) EncodeSpecial(text string) []int {
	for id, m := range controlMarkers {
		if text == m {
			return []int{id}
		}
	}
	return bytesTokenizer{}.Encode(text)
}

func (controlTokenizer) ContainsControlToken(text string) bool {
	for _, m := range controlMarkers {
		if strings.Contains(text, m) {
			return true
		}
	}
	return false
}

// Without Special a generated control token adds no text, as llama-server
// prints it without --special, but the template's parser markers stay.
func TestControlTokensInReplies(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	ids := append(append([]int{'h', 'i'}, 300, 302, 301), []int{'!'}...)
	for _, c := range []struct {
		special bool
		want    string
	}{
		{false, "hi<tool_call>!"},
		{true, "hi<|im_start|><|fim_prefix|><tool_call>!"},
	} {
		h, err := New(Config{
			Model: "qwen", Context: 4096, Vocabulary: 303, EOS: []int{0}, Tokenizer: controlTokenizer{}, Template: tpl,
			Generation: GenerationDefaults{Special: c.special},
			Engine: testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
				return &testStream{ids: ids}, nil
			}),
		})
		if err != nil {
			t.Fatal(err)
		}
		if got := *decodeReply(t, post(h, "/v1/completions", `{"model":"qwen","prompt":"x"}`)).Choices[0].Text; got != c.want {
			t.Errorf("special=%v: %q, want %q", c.special, got, c.want)
		}
	}
}
