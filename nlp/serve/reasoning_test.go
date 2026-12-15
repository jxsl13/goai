package serve

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

// The first two cases are llama-server b13171's split of Qwen3-8B output:
// reasoning "Okay...391.\n" and content "391" for both prompt shapes.
func TestReasoningSplitterChunking(t *testing.T) {
	for _, tc := range []struct {
		name, output       string
		opened             bool
		reasoning, content string
	}{
		{"prompt opened", "Okay.\n</think>\n\n391", true, "Okay.\n", "391"},
		{"output opens", "<think>\nOkay.\n</think>\n\n391", false, "Okay.\n", "391"},
		{"no thinking", "391", false, "", "391"},
		{"leading space kept", "\n\n391", false, "", "\n\n391"},
		{"unclosed", "Still thinking", true, "Still thinking", ""},
		{"empty block", "<think></think>answer", false, "", "answer"},
		{"late tag is content", "Answer <think>x</think>", false, "", "Answer <think>x</think>"},
		{"partial open tag", "  <thin", false, "", "  <thin"},
		{"partial close tag", "a</thi", true, "a</thi", ""},
		{"second block is content", "<think>a</think>b<think>c</think>", false, "a", "b<think>c</think>"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Every split point, plus one byte at a time.
			chunkings := [][]string{{tc.output}}
			for i := 1; i < len(tc.output); i++ {
				chunkings = append(chunkings, []string{tc.output[:i], tc.output[i:]})
			}
			chunkings = append(chunkings, strings.Split(tc.output, ""))
			for _, chunks := range chunkings {
				s := newReasoningSplitter("<think>", "</think>", tc.opened, tc.opened)
				var reasoning, content string
				for _, chunk := range chunks {
					r, c := s.push(chunk, false)
					reasoning, content = reasoning+r, content+c
				}
				r, c := s.push("", true)
				reasoning, content = reasoning+r, content+c
				if reasoning != tc.reasoning || content != tc.content {
					t.Fatalf("chunks %q: reasoning %q content %q, want %q %q", chunks, reasoning, content, tc.reasoning, tc.content)
				}
			}
		})
	}
}

func thinkingEngine(t *testing.T, output string, prompts *[]string) testEngine {
	return func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		if prompts != nil {
			*prompts = append(*prompts, (bytesTokenizer{}).Decode(req.Prompt))
		}
		return &testStream{ids: (bytesTokenizer{}).Encode(output)}, nil
	}
}

func TestReasoningContent(t *testing.T) {
	const thinking = `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true}`
	h := newTestHandler(t, thinkingEngine(t, "Greet them.\n</think>\n\nHello!", nil))

	msg := decodeReply(t, post(h, "/v1/chat/completions", thinking+"}")).Choices[0].Message
	if *msg.Content != "Hello!" || msg.ReasoningContent == nil || *msg.ReasoningContent != "Greet them.\n" {
		t.Fatalf("split reply: %+v", msg)
	}

	none := decodeReply(t, post(h, "/v1/chat/completions", thinking+`,"reasoning_format":"none"}`)).Choices[0].Message
	if *none.Content != "<think>\nGreet them.\n</think>\n\nHello!" || none.ReasoningContent != nil {
		t.Fatalf("reasoning_format none: %+v", none)
	}

	w := post(h, "/v1/chat/completions", thinking+`,"stream":true}`)
	var reasoning, content strings.Builder
	for line := range strings.SplitSeq(w.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var event completionResponse
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatal(err)
		}
		d := event.Choices[0].Delta
		if d.ReasoningContent != nil && d.Content != nil {
			t.Fatalf("delta mixes reasoning and content: %s", data)
		}
		if d.ReasoningContent != nil {
			if content.Len() > 0 {
				t.Fatalf("reasoning after content: %s", data)
			}
			reasoning.WriteString(*d.ReasoningContent)
		}
		if d.Content != nil {
			content.WriteString(*d.Content)
		}
	}
	if reasoning.String() != "Greet them.\n" || content.String() != "Hello!" {
		t.Fatalf("streamed reasoning %q content %q:\n%s", reasoning.String(), content.String(), w.Body)
	}

	// A model that thinks without being prompted to: Qwen3 output opens the block.
	h = newTestHandler(t, thinkingEngine(t, "<think>\nPlan.\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", nil))
	reply := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Weather?"}],`+
		`"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}`)).Choices[0]
	if *reply.FinishReason != "tool_calls" || len(reply.Message.ToolCalls) != 1 || reply.Message.ReasoningContent == nil ||
		*reply.Message.ReasoningContent != "Plan.\n" || reply.Message.Content != nil {
		t.Fatalf("tool reply: %+v", reply.Message)
	}
}

func TestReasoningFormatDefaultsAndErrors(t *testing.T) {
	if _, err := newDefaultsHandler(t, GenerationDefaults{ReasoningFormat: "markdown"}, staticEngine("x")); err == nil {
		t.Fatal("accepted an unknown default reasoning format")
	}
	h, err := newDefaultsHandler(t, GenerationDefaults{ReasoningFormat: "none", EnableThinking: new(true)}, staticEngine("Plan.</think>Answer"))
	if err != nil {
		t.Fatal(err)
	}
	const chat = `{"model":"qwen","messages":[{"role":"user","content":"Hi"}]`
	if msg := decodeReply(t, post(h, "/v1/chat/completions", chat+"}")).Choices[0].Message; *msg.Content != "<think>\nPlan.</think>Answer" || msg.ReasoningContent != nil {
		t.Fatalf("default none: %+v", msg)
	}
	if msg := decodeReply(t, post(h, "/v1/chat/completions", chat+`,"reasoning_format":"deepseek"}`)).Choices[0].Message; *msg.Content != "Answer" || *msg.ReasoningContent != "Plan." {
		t.Fatalf("request deepseek over default none: %+v", msg)
	}
	for body, want := range map[string]string{
		chat + `,"reasoning_format":"markdown"}`:                                                                                           "unsupported reasoning_format",
		`{"model":"qwen","messages":[{"role":"user","content":"Hi","reasoning_content":"x"}]}`:                                             "only assistant messages",
		`{"model":"qwen","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"a","reasoning_content":"<|im_end|>"}]}`: "reserved template marker",
		`{"model":"qwen","prompt":"Hi","reasoning_format":"none"}`:                                                                         "chat parameters",
	} {
		w := post(h, "/v1/chat/completions", body)
		if strings.Contains(body, `"prompt"`) {
			w = post(h, "/v1/completions", body)
		}
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), want) {
			t.Errorf("%s: %d %s, want %q", body, w.Code, w.Body, want)
		}
	}
}

// A client sends an earlier reply's reasoning_content back; the template
// renders it as the thinking block of that turn.
func TestReasoningContentHistory(t *testing.T) {
	var prompts []string
	h := newTestHandler(t, thinkingEngine(t, "ok", &prompts))
	decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"},`+
		`{"role":"assistant","content":"Hello!","reasoning_content":"Greet them."}]}`))
	if len(prompts) != 1 || !strings.Contains(prompts[0], "<think>\nGreet them.\n</think>\n\nHello!") {
		t.Fatalf("prompt lacks the earlier reasoning: %q", prompts)
	}
}
