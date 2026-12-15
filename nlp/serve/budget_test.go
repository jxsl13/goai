package serve

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// thinkingModel is an engine whose model thinks "a" forever and, once its
// history closes the thinking block, answers "ok" and stops. It draws every
// token through the request's sampler, as the scheduler does.
func thinkingModel(prompts *[][]int) testEngine {
	return func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		if prompts != nil {
			*prompts = append(*prompts, req.Prompt)
		}
		history := append([]int(nil), req.Prompt...)
		var out []int
		for len(out) < req.MaxNew {
			want := int('a')
			if text := string(bytesOf(out)); strings.Contains(text, "</think>") {
				answer := text[strings.Index(text, "</think>")+len("</think>"):]
				want = 0 // EOS
				if len(answer) < len("ok") {
					want = int("ok"[len(answer)])
				}
			}
			logits := make([]float64, 256)
			logits[want] = 10
			next := want
			if req.Sampler != nil {
				next = req.Sampler.SampleWithHistory(logits, history)
			}
			if next == 0 {
				break
			}
			out, history = append(out, next), append(history, next)
		}
		return &testStream{ids: out}, nil
	}
}

func bytesOf(ids []int) []byte {
	b := make([]byte, len(ids))
	for i, id := range ids {
		b[i] = byte(id)
	}
	return b
}

func budgetHandler(t *testing.T, budget *int, message string) http.Handler {
	t.Helper()
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	h, err := New(Config{
		Model: "qwen", Context: 2048, Vocabulary: 256, EOS: []int{0},
		Tokenizer: bytesTokenizer{}, Template: tpl, Engine: thinkingModel(nil),
		Generation: GenerationDefaults{ReasoningBudget: budget, ReasoningBudgetMessage: message},
	})
	if err != nil {
		t.Fatal(err)
	}
	return h
}

// The qwen35 thinking prompt ends with "<think>\n", and like llama-server
// the budget counts that newline, so a budget of 3 leaves two tokens.
func TestReasoningBudget(t *testing.T) {
	const thinking = `{"model":"qwen","max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true}`
	three := 3
	for _, tc := range []struct {
		name               string
		budget             *int
		message, extra     string
		reasoning, content string
		unrestrictedFinish bool
	}{
		{name: "server budget", budget: &three, reasoning: "aa", content: "ok"},
		{name: "server message", budget: &three, message: " Enough.", reasoning: "aa Enough.", content: "ok"},
		{name: "request budget", extra: `,"reasoning_budget_tokens":5`, reasoning: "aaaa", content: "ok"},
		{name: "thinking_budget_tokens alias", extra: `,"thinking_budget_tokens":2`, reasoning: "a", content: "ok"},
		{name: "request overrides server", budget: &three, extra: `,"reasoning_budget_tokens":2`, reasoning: "a", content: "ok"},
		{name: "minus one keeps server", budget: &three, extra: `,"reasoning_budget_tokens":-1`, reasoning: "aa", content: "ok"},
		{name: "request message", budget: &three, extra: `,"reasoning_budget_message":"!"`, reasoning: "aa!", content: "ok"},
		{name: "zero ends at once", extra: `,"reasoning_budget_tokens":0`, reasoning: "", content: "ok"},
		{name: "unrestricted", reasoning: strings.Repeat("a", 40), unrestrictedFinish: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := budgetHandler(t, tc.budget, tc.message)
			reply := decodeReply(t, post(h, "/v1/chat/completions", thinking+tc.extra+"}"))
			msg := reply.Choices[0].Message
			reasoning := ""
			if msg.ReasoningContent != nil {
				reasoning = *msg.ReasoningContent
			}
			content := ""
			if msg.Content != nil {
				content = *msg.Content
			}
			if reasoning != tc.reasoning || content != tc.content {
				t.Fatalf("reasoning %q content %q, want %q %q", reasoning, content, tc.reasoning, tc.content)
			}
			if tc.unrestrictedFinish != (*reply.Choices[0].FinishReason == "length") {
				t.Fatalf("finish %q", *reply.Choices[0].FinishReason)
			}
		})
	}

	// Without thinking the template opens no block, so no budget applies.
	h := budgetHandler(t, new(int), "")
	if w := post(h, "/v1/chat/completions", `{"model":"qwen","max_tokens":4,"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":false}}`); w.Code != http.StatusOK {
		t.Fatalf("no thinking: %d %s", w.Code, w.Body)
	}
	if w := post(h, "/v1/chat/completions", thinking+`,"reasoning_budget_tokens":-2}`); w.Code != http.StatusBadRequest {
		t.Fatalf("budget -2: %d %s", w.Code, w.Body)
	}
}

// The sampler counts a budget only inside a block, waits for a split
// character to finish and starts a new budget at a later start tag, as
// llama.cpp's common_reasoning_budget. Each script byte is the token the
// model wants at that step; forced tokens replace it.
func TestBudgetSamplerStates(t *testing.T) {
	enc := bytesTokenizer{}.Encode
	// Like llama.cpp, each token's own text decides: a lone lead or
	// continuation byte is not a whole character.
	complete := func(id int) bool { return utf8Complete(string([]byte{byte(id)})) }
	run := func(s *budgetSampler, prompt []int, script string) string {
		history := append([]int(nil), prompt...)
		for i := 0; i < len(script); i++ {
			logits := make([]float64, 256)
			logits[script[i]] = 1
			history = append(history, s.SampleWithHistory(logits, history))
		}
		return string(bytesOf(history[len(prompt):]))
	}
	for _, tc := range []struct {
		name           string
		budget         int
		forced, prompt string
		script, want   string
	}{
		{"counts only inside", 2, "</t>", "", "xy<t>abcdefgh", "xy<t>ab</t>gh"},
		{"natural end and new block", 9, "</t>", "", "<t>a</t>b<t>cdefghijklmn", "<t>a</t>b<t>cdefghijk</t"},
		{"prompt opens with message", 1, "!</t>", "q<t>", "abcdefgh", "a!</t>gh"},
		{"waits for whole character", 1, "</t>", "<t>", "\xc3\xa9zzzzz", "\xc3\xa9z</t>"},
		{"zero forces at once", 0, "</t>", "<t>", "abcdef", "</t>ef"},
		{"forced end already written", 0, "</t>", "", "<t></t>xy", "<t></t>xy"},
		{"zero after prompt newline", 0, "</t>", "<t>\n", "abcdef", "</t>ef"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newBudgetSampler(nil, enc("<t>"), enc("</t>"), enc(tc.forced), tc.budget, complete, enc(tc.prompt))
			if got := run(s, enc(tc.prompt), tc.script); got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func BenchmarkReasoningBudget(b *testing.B) {
	tok := bytesTokenizer{}
	complete := func(id int) bool { return utf8Complete(tok.Decode([]int{id})) }
	b.ReportAllocs()
	for b.Loop() {
		s := newBudgetSampler(nil, []int{1}, []int{2}, []int{2}, 512, complete, []int{1})
		for range 512 {
			s.accept('a', false)
		}
		if s.state != budgetForcing {
			b.Fatal("did not close at the budget")
		}
	}
}

func TestBudgetChecksBytesOnlyAtBoundary(t *testing.T) {
	var checked []int
	s := newBudgetSampler(nil, []int{1}, []int{2}, []int{2}, 3, func(id int) bool {
		checked = append(checked, id)
		return id == 6
	}, []int{1})
	for _, id := range []int{3, 4, 5, 6} {
		s.accept(id, false)
	}
	if len(checked) != 2 || checked[0] != 5 || checked[1] != 6 || s.state != budgetForcing {
		t.Fatalf("checked %v, state %d", checked, s.state)
	}
}

func TestReasoningBudgetSnapshot(t *testing.T) {
	budget := 3
	h := budgetHandler(t, &budget, "")
	budget = 0
	reply := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true}}`))
	if got := reply.Choices[0].Message.ReasoningContent; got == nil || *got != "aa" {
		t.Fatal("server budget changed after New")
	}
}

// As in llama-server b13171, --skip-chat-parsing applies no thinking
// budget: Qwen3-8B with --reasoning-budget 2 still thinks past two tokens
// there ("<think>\nOkay, so I need to figure out what ").
func TestReasoningBudgetWithoutParsing(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	three := 3
	h, err := New(Config{
		Model: "qwen", Context: 2048, Vocabulary: 256, EOS: []int{0},
		Tokenizer: bytesTokenizer{}, Template: tpl, Engine: thinkingModel(nil),
		Generation: GenerationDefaults{ReasoningBudget: &three, SkipChatParsing: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	msg := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","max_tokens":40,"temperature":0,"messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true}}`)).Choices[0].Message
	if msg.Content == nil || *msg.Content != strings.Repeat("a", 40) || msg.ReasoningContent != nil {
		t.Fatalf("raw reply %+v", msg)
	}
}
