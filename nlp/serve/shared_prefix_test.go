package serve

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

type countingTokenizer struct {
	bytesTokenizer
	encoded *int
}

func (t countingTokenizer) EncodeSpecial(s string) []int {
	*t.encoded += len(s)
	return t.bytesTokenizer.EncodeSpecial(s)
}

// Chat requests mark the part of their prompt that another conversation
// with the same system prompt and tools repeats.
func TestChatMarksSharedPrefix(t *testing.T) {
	var seen gpu.BatchRequest
	engine := testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		seen = req
		return &testStream{ids: []int{97}}, nil
	})
	bos, encoded := 1, 0
	handler := func(family string, bos *int) http.Handler {
		tpl, err := nlp.NewChatTemplate(family)
		if err != nil {
			t.Fatal(err)
		}
		h, err := New(Config{Model: "m", Context: 16384, Vocabulary: 256, EOS: []int{0}, BOS: bos,
			Tokenizer: countingTokenizer{encoded: &encoded}, Template: tpl, Engine: engine, Generation: GenerationDefaults{MaxTokens: 4}})
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	system := strings.Repeat("Answer in short sentences. ", 100) + "é"
	tools := `,"tools":[{"type":"function","function":{"name":"find","description":"` + strings.Repeat("Finds things. ", 100) + `","parameters":{"type":"object"}}}]`
	ask := func(h http.Handler, extra string, messages ...string) gpu.BatchRequest {
		t.Helper()
		var list []map[string]string
		for i := 0; i < len(messages); i += 2 {
			list = append(list, map[string]string{"role": messages[i], "content": messages[i+1]})
		}
		raw, err := json.Marshal(list)
		if err != nil {
			t.Fatal(err)
		}
		seen = gpu.BatchRequest{}
		if w := post(h, "/v1/chat/completions", `{"model":"m","messages":`+string(raw)+extra+`}`); w.Code != http.StatusOK {
			t.Fatalf("%d %s", w.Code, w.Body)
		}
		return seen
	}
	for _, family := range []string{"qwen35", "chatml", "llama3", "gemma"} {
		for _, start := range []*int{nil, &bos} {
			h := handler(family, start)
			a := ask(h, "", "system", system, "user", "first question")
			b := ask(h, "", "system", system, "user", "another one", "assistant", "yes", "user", "and then")
			same := 0
			for same < min(len(a.Prompt), len(b.Prompt)) && a.Prompt[same] == b.Prompt[same] {
				same++
			}
			if a.SharedPrefix != b.SharedPrefix || a.SharedPrefix < len(system) || a.SharedPrefix != same-1 {
				t.Errorf("%s: marked %d and %d tokens, the prompts share %d", family, a.SharedPrefix, b.SharedPrefix, same)
			}
		}
	}
	h := handler("qwen35", nil)
	if got := ask(h, tools, "user", "hi").SharedPrefix; got < 1400 {
		t.Errorf("tool declarations without a system prompt: marked %d tokens", got)
	}
	for name, messages := range map[string][]string{
		"no system prompt":    {"user", system},
		"short system prompt": {"system", "Be brief.", "user", system},
	} {
		if got := ask(h, "", messages...).SharedPrefix; got != 0 {
			t.Errorf("%s: marked %d tokens", name, got)
		}
	}
	// The next turn does not tokenize the system prompt a second time.
	ask(h, "", "system", system, "user", "first question")
	encoded = 0
	if turn := ask(h, "", "system", system, "user", "next question"); encoded >= 2*len(system) || turn.SharedPrefix == 0 {
		t.Errorf("a later turn encoded %d bytes for a prompt of %d", encoded, len(turn.Prompt))
	}
	if other := ask(h, "", "system", system[:len(system)/2], "user", "first question"); other.SharedPrefix > len(system)/2+100 {
		t.Errorf("a shorter system prompt marked %d tokens", other.SharedPrefix)
	}
}
