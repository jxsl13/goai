package serve

import (
	"context"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// The server default and a request's preserve_reasoning decide whether
// earlier reasoning reaches the prompt; without either the template decides.
func TestPreserveReasoning(t *testing.T) {
	const history = `{"model":"granite","messages":[{"role":"user","content":"First?"},{"role":"assistant","content":"One.","reasoning_content":"Think one."},{"role":"user","content":"Second?"}]`
	tpl, err := nlp.NewChatTemplate("granite4")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name     string
		server   *bool
		kwargs   string
		preserve bool
	}{
		{"template default", nil, "", false},
		{"server on", new(true), "", true},
		{"server off", new(false), "", false},
		{"request on", new(false), `,"chat_template_kwargs":{"preserve_reasoning":true}`, true},
		{"request off", new(true), `,"chat_template_kwargs":{"preserve_reasoning":false}`, false},
	} {
		var prompt string
		h, err := New(Config{
			Model: "granite", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl,
			Generation: GenerationDefaults{PreserveReasoning: c.server},
			Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
				prompt = (bytesTokenizer{}).Decode(req.Prompt)
				return &testStream{ids: (bytesTokenizer{}).Encode("ok")}, nil
			}),
		})
		if err != nil {
			t.Fatal(err)
		}
		if w := post(h, "/v1/chat/completions", history+c.kwargs+"}"); w.Code != 200 || strings.Contains(prompt, "Think one.") != c.preserve {
			t.Errorf("%s: %d, prompt %q", c.name, w.Code, prompt)
		}
	}
}
