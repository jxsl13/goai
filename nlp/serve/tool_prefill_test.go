package serve

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// After a tool call the server predicts the next prompt. It has to match what
// the client then sends, up to the tool's result.
func TestPrefillToolTurn(t *testing.T) {
	const tools = `,"tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}]}`
	const call = "\n<tool_call>\n<function=run>\n<parameter=cmd>\nls -l\n</parameter>\n</function>\n</tool_call>"
	const omits = `{"role":"assistant","content":"Hello."},`
	const keeps = `{"role":"assistant","content":"Hello.","reasoning_content":"Greet."},`
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	bos := 1
	for _, tc := range []struct {
		name, earlier, reply string
		reasoning            bool // the client sends the reasoning back
		want                 bool
		stream               bool
	}{
		{name: "reasoning left out", earlier: omits, reply: "I list files.\n</think>\n\nLook:" + call, want: true},
		{name: "streamed", earlier: omits, reply: "I list files.\n</think>\n\nLook:" + call, want: true, stream: true},
		{name: "reasoning kept", earlier: keeps, reply: "I list files.\n</think>\n\nLook:\n" + call + "<|im_end|>", reasoning: true},
		{name: "unknown client", reply: "I list files.\n</think>\n\nLook:" + call},
		{name: "no tool call", earlier: omits, reply: "I say hi.\n</think>\n\nHi."},
	} {
		var prompt []int
		warmed := make(chan gpu.BatchRequest, 1)
		h, err := New(Config{Model: "m", Context: 16384, Vocabulary: 256, EOS: []int{0}, BOS: &bos,
			Tokenizer: bytesTokenizer{}, Template: tpl, Generation: GenerationDefaults{MaxTokens: 400},
			PrefillToolTurn: func(req gpu.BatchRequest) { warmed <- req },
			Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
				prompt = req.Prompt
				return &testStream{ids: (bytesTokenizer{}).Encode(tc.reply)}, nil
			})})
		if err != nil {
			t.Fatal(err)
		}
		head := `{"model":"m","chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"Hi"},` + tc.earlier + `{"role":"user","content":"What is here?"}`
		body := head + "]" + tools
		if tc.stream {
			body = strings.TrimSuffix(body, "}") + `,"stream":true}`
		}
		if w := post(h, "/v1/chat/completions", body); w.Code != 200 {
			t.Fatalf("%s: %d %s", tc.name, w.Code, w.Body)
		}
		var got gpu.BatchRequest
		select {
		case got = <-warmed:
		case <-time.After(200 * time.Millisecond):
		}
		if (len(got.Prompt) != 0) != tc.want {
			t.Errorf("%s: warmed %d tokens, want any %t", tc.name, len(got.Prompt), tc.want)
			continue
		}
		if !tc.want {
			continue
		}
		first := prompt
		args, _ := json.Marshal(`{"cmd":"ls -l"}`)
		turn := `,{"role":"assistant","content":"Look:","tool_calls":[{"id":"c","type":"function","function":{"name":"run","arguments":` + string(args) + `}}]},{"role":"tool","tool_call_id":"c","content":"total 0"}`
		if w := post(h, "/v1/chat/completions", head+turn+"]"+tools); w.Code != 200 {
			t.Fatalf("%s: %d %s", tc.name, w.Code, w.Body)
		}
		n := len(got.Prompt)
		if n <= len(first) || n > len(prompt) || !slices.Equal(got.Prompt, prompt[:n]) ||
			!strings.HasPrefix((bytesTokenizer{}).Decode(prompt[n:]), "total 0") {
			t.Errorf("%s: predicted %q of %q", tc.name, (bytesTokenizer{}).Decode(got.Prompt), (bytesTokenizer{}).Decode(prompt))
		}
	}
}

// gatedTokenizer blocks once armed.
type gatedTokenizer struct {
	bytesTokenizer
	armed *atomic.Bool
	gate  chan struct{}
}

func (g gatedTokenizer) wait() {
	if g.armed.Load() {
		<-g.gate
	}
}

func (g gatedTokenizer) Encode(text string) []int { g.wait(); return g.bytesTokenizer.Encode(text) }
func (g gatedTokenizer) EncodeSpecial(text string) []int {
	g.wait()
	return g.bytesTokenizer.EncodeSpecial(text)
}

// Another request that arrives during the prediction makes it useless.
func TestPrefillToolTurnYields(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	const reply = "I list files.\n</think>\n\nLook:\n<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>"
	for _, busy := range []bool{false, true} {
		tok := gatedTokenizer{armed: new(atomic.Bool), gate: make(chan struct{})}
		warmed := make(chan gpu.BatchRequest, 1)
		h, err := New(Config{Model: "m", Context: 16384, Vocabulary: 256, EOS: []int{0}, Tokenizer: tok, Template: tpl,
			Generation: GenerationDefaults{MaxTokens: 400}, PrefillToolTurn: func(req gpu.BatchRequest) { warmed <- req },
			Engine: testEngine(func(context.Context, gpu.BatchRequest) (Stream, error) {
				tok.armed.Store(true)
				return &testStream{ids: (bytesTokenizer{}).Encode(reply)}, nil
			})})
		if err != nil {
			t.Fatal(err)
		}
		body := `{"model":"m","chat_template_kwargs":{"enable_thinking":true},"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."},{"role":"user","content":"List."}],"tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}]}`
		if w := post(h, "/v1/chat/completions", body); w.Code != 200 {
			t.Fatal(w.Code, w.Body)
		}
		if busy {
			if w := post(h, "/v1/completions", `{"model":"m","prompt":[1,2]}`); w.Code != 200 {
				t.Fatal(w.Code, w.Body)
			}
		}
		close(tok.gate)
		select {
		case <-warmed:
			if busy {
				t.Error("evaluated a prediction after another request")
			}
		case <-time.After(300 * time.Millisecond):
			if !busy {
				t.Error("the prediction got lost")
			}
		}
	}
}
