package serve

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// textStream generates the bytes of a text and then fails with err, or ends.
type textStream struct {
	text string
	err  error
}

func (s *textStream) Next(context.Context) (int, error) {
	if s.text == "" {
		if s.err != nil {
			return 0, s.err
		}
		return 0, io.EOF
	}
	id := int(s.text[0])
	s.text = s.text[1:]
	return id, nil
}

func (*textStream) CachedPromptTokens() int { return 3 }

// messagesHandler serves reply to every request and stores the last one.
func messagesHandler(t *testing.T, family, reply string, streamErr error, g GenerationDefaults) (http.Handler, *gpu.BatchRequest) {
	t.Helper()
	tpl, err := nlp.NewChatTemplate(family)
	if err != nil {
		t.Fatal(err)
	}
	seen := new(gpu.BatchRequest)
	h, err := New(Config{Model: "m", Context: 2048, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl, Generation: g,
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			*seen = req
			return &textStream{reply, streamErr}, nil
		})})
	if err != nil {
		t.Fatal(err)
	}
	return h, seen
}

const weatherTool = `"tools":[{"name":"weather","description":"d","input_schema":{"type":"object","properties":{"city":{"type":"string"}}},"cache_control":{"type":"ephemeral"}}]`
const weatherReply = "Let me look.\n\n<tool_call>\n<function=weather>\n<parameter=city>\nBonn\n</parameter>\n</function>\n</tool_call>"

// TestMessagesPrompt checks that a Messages request renders the same prompt
// as the chat request it stands for.
func TestMessagesPrompt(t *testing.T) {
	h, seen := messagesHandler(t, "qwen35", "ok", nil, GenerationDefaults{})
	const chatTools = `"tools":[{"type":"function","function":{"name":"weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	for _, tc := range []struct{ name, messages, chat string }{
		{"text", `"messages":[{"role":"user","content":"hi"}]`, `"messages":[{"role":"user","content":"hi"}]`},
		{"system and blocks",
			`"system":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}},{"type":"text","text":"b"}],"messages":[{"role":"user","content":[{"type":"text","text":"c"},{"type":"text","text":"d"}]}]`,
			`"messages":[{"role":"system","content":"ab"},{"role":"user","content":"cd"}]`},
		{"billing header",
			`"system":"x-anthropic-billing-header: cc_version=2; cch=a5145;You","messages":[{"role":"user","content":"c"}]`,
			`"messages":[{"role":"system","content":"x-anthropic-billing-header: cc_version=2; cch=fffff;You"},{"role":"user","content":"c"}]`},
		{"tool turn with results out of order",
			weatherTool + `,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"redacted_thinking","data":"x"},{"type":"text","text":"x"},{"type":"tool_use","id":"1","name":"weather","input":{"city":"Bonn"}},{"type":"tool_use","id":"2","name":"weather","input":{}}]},
			{"role":"user","content":[{"type":"text","text":"next"},{"type":"tool_result","tool_use_id":"2","content":[{"type":"text","text":"r2"}]},{"type":"tool_result","tool_use_id":"1","content":"r1"}]}]`,
			chatTools + `,"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning_content":"t","content":"x","tool_calls":[{"id":"1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Bonn\"}"}},{"id":"2","type":"function","function":{"name":"weather","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"1","content":"r1"},{"role":"tool","tool_call_id":"2","content":"r2"},{"role":"user","content":"next"}]`},
		{"thinking off", `"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]`,
			`"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"hi"}]`},
		{"tools off", weatherTool + `,"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"hi"}]`, `"messages":[{"role":"user","content":"hi"}]`},
	} {
		if w := post(h, "/v1/chat/completions", `{"model":"m",`+tc.chat+`}`); w.Code != 200 {
			t.Fatalf("%s: chat status %d %s", tc.name, w.Code, w.Body)
		}
		want := string(byteText(seen.Prompt))
		if w := post(h, "/v1/messages", `{"model":"m","max_tokens":9,`+tc.messages+`}`); w.Code != 200 {
			t.Errorf("%s: status %d %s", tc.name, w.Code, w.Body)
		} else if got := string(byteText(seen.Prompt)); got != want {
			t.Errorf("%s: prompt\n%s\nwant\n%s", tc.name, got, want)
		}
		var count map[string]int
		w := post(h, "/v1/messages/count_tokens", `{"model":"m",`+tc.messages+`}`)
		if json.Unmarshal(w.Body.Bytes(), &count) != nil || count["input_tokens"] != len(want) {
			t.Errorf("%s: count %s, want %d", tc.name, w.Body, len(want))
		}
	}
}

func byteText(ids []int) []byte {
	out := make([]byte, len(ids))
	for i, id := range ids {
		out[i] = byte(id)
	}
	return out
}

func TestMessagesReply(t *testing.T) {
	const usage = `"cache_creation_input_tokens":0,"cache_read_input_tokens":3,"output_tokens":`
	for _, tc := range []struct{ name, reply, fields, want string }{
		{"text", "ok", `"max_tokens":9`, `"content":[{"text":"ok","type":"text"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":N,` + usage + `2}`},
		{"limit", "long", `"max_tokens":2`, `"content":[{"text":"lo","type":"text"}],"stop_reason":"max_tokens","stop_sequence":null,"usage":{"input_tokens":N,` + usage + `2}`},
		{"stop", "a;b.", `"max_tokens":9,"stop_sequences":[".",";"]`, `"content":[{"text":"a","type":"text"}],"stop_reason":"stop_sequence","stop_sequence":";","usage":{"input_tokens":N,` + usage + `2}`},
		{"thinking", "why</think>\n\nok", `"thinking":{"type":"adaptive"}`, `"content":[{"signature":"","thinking":"why","type":"thinking"},{"text":"ok","type":"text"}],"stop_reason":"end_turn"`},
		{"tool", weatherReply, `"thinking":{"type":"disabled"},` + weatherTool, `"content":[{"text":"Let me look.","type":"text"},{"id":"call-1-0","input":{"city":"Bonn"},"name":"weather","type":"tool_use"}],"stop_reason":"tool_use"`},
		{"empty", "", `"max_tokens":9`, `"content":[],"stop_reason":"end_turn"`},
	} {
		h, seen := messagesHandler(t, "qwen35", tc.reply, nil, GenerationDefaults{EnableThinking: new(false)})
		w := post(h, "/v1/messages", `{"model":"m","messages":[{"role":"user","content":"hi"}],`+tc.fields+`}`)
		got := w.Body.String()
		want := strings.Replace(tc.want, "N,", jsonNumber(len(seen.Prompt)-3)+",", 1)
		if w.Code != 200 || !strings.HasPrefix(got, `{"id":"msg_`) || !strings.Contains(got, `"type":"message","role":"assistant","model":"m",`+want) {
			t.Errorf("%s: status %d\n%s\nwant\n%s", tc.name, w.Code, got, want)
		}
	}
}

func jsonNumber(n int) string {
	raw, _ := json.Marshal(n)
	return string(raw)
}

// streamEvents returns the names of the events in a stream, with the deltas
// of a block joined, and checks each event's framing.
func streamEvents(t *testing.T, body string) []string {
	t.Helper()
	var out []string
	for frame := range strings.SplitSeq(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		name, data, ok := strings.Cut(strings.TrimPrefix(frame, "event: "), "\ndata: ")
		var event struct {
			Type  string
			Index int
			Block struct {
				Type string
				Name string
			} `json:"content_block"`
			Delta map[string]any
			Error struct{ Type, Message string }
		}
		if !ok || json.Unmarshal([]byte(data), &event) != nil || event.Type != name {
			t.Fatalf("bad frame %q", frame)
		}
		switch name {
		case "content_block_start":
			name = strings.TrimSpace("start " + jsonNumber(event.Index) + " " + event.Block.Type + " " + event.Block.Name)
		case "content_block_stop":
			name = "stop " + jsonNumber(event.Index)
		case "content_block_delta":
			kind := event.Delta["type"].(string)
			text := ""
			for _, field := range []string{"text", "thinking", "partial_json"} {
				if s, ok := event.Delta[field].(string); ok {
					text = s
				}
			}
			prefix := kind + " " + jsonNumber(event.Index) + ": "
			if n := len(out); n > 0 && strings.HasPrefix(out[n-1], prefix) {
				out[n-1] += text
				continue
			}
			name = prefix + text
		case "message_delta":
			name += " " + event.Delta["stop_reason"].(string)
		case "error":
			name += " " + event.Error.Type + " " + event.Error.Message
		}
		out = append(out, name)
	}
	return out
}

func TestMessagesStream(t *testing.T) {
	for _, tc := range []struct {
		name, reply, fields string
		err                 error
		want                string
	}{
		{"text", "ok", `"max_tokens":9`, nil, "message_start|start 0 text|text_delta 0: ok|stop 0|message_delta end_turn|message_stop"},
		{"empty", "", `"max_tokens":9`, nil, "message_start|message_delta end_turn|message_stop"},
		{"thinking", "why</think>\n\nok", `"thinking":{"type":"enabled","budget_tokens":99}`, nil,
			"message_start|start 0 thinking|thinking_delta 0: why|signature_delta 0: |stop 0|start 1 text|text_delta 1: ok|stop 1|message_delta end_turn|message_stop"},
		{"tools", weatherReply + strings.TrimPrefix(weatherReply, "Let me look.\n\n"), weatherTool, nil,
			`message_start|start 0 text|text_delta 0: Let me look.|stop 0|start 1 tool_use weather|input_json_delta 1: {"city":"Bonn"}|stop 1|start 2 tool_use weather|input_json_delta 2: {"city":"Bonn"}|stop 2|message_delta tool_use|message_stop`},
		{"failure", "ok", `"max_tokens":9`, errors.New("broken"), "message_start|start 0 text|text_delta 0: ok|error api_error broken"},
	} {
		h, _ := messagesHandler(t, "qwen35", tc.reply, tc.err, GenerationDefaults{EnableThinking: new(false)})
		w := post(h, "/v1/messages", `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}],`+tc.fields+`}`)
		if got := strings.Join(streamEvents(t, w.Body.String()), "|"); got != tc.want {
			t.Errorf("%s: events\n%s\nwant\n%s", tc.name, got, tc.want)
		}
	}
}

// TestMessagesSettings checks the fields that select sampling, length and
// thinking.
func TestMessagesSettings(t *testing.T) {
	h, seen := messagesHandler(t, "qwen35", "ok", nil, GenerationDefaults{})
	w := post(h, "/v1/messages", `{"model":"m","max_tokens":999999,"temperature":0.5,"top_p":0.6,"top_k":7,"extra_params":{"min_p":0.2,"max_tokens":1},"metadata":{"user_id":"u"},"messages":[{"role":"user","content":"hi"}]}`)
	s, _ := seen.Sampler.(*nlp.Sampler)
	if w.Code != 200 || s == nil || s.Temperature != 0.5 || s.TopP != 0.6 || s.TopK != 7 || s.MinP != 0.2 || seen.MaxNew != 2048-len(seen.Prompt) {
		t.Errorf("status %d %s, sampler %+v, limit %d", w.Code, w.Body, s, seen.MaxNew)
	}
	const hi = `"messages":[{"role":"user","content":"hi"}]`
	for _, tc := range []struct {
		family, fields string
		thinking       *bool
		has, lacks     string
	}{
		{"qwen38", `"output_config":{"effort":"max"}`, nil, "effort is set to xhigh", "</think>"},
		{"qwen38", `"output_config":{"effort":"high"}`, nil, "effort is set to xhigh", ""},
		{"qwen38", `"output_config":{"effort":"low"}`, nil, "effort is set to low", ""},
		{"qwen35", `"output_config":{"effort":"high"}`, new(false), "</think>", ""},
		{"qwen35", `"output_config":{"effort":"high"},"thinking":{"type":"adaptive"}`, new(false), "<think>", "</think>"},
		{"chatml", `"output_config":{"effort":"high"},"thinking":{"type":"enabled","budget_tokens":5}`, nil, "assistant", "think"},
	} {
		h, seen := messagesHandler(t, tc.family, "ok", nil, GenerationDefaults{EnableThinking: tc.thinking})
		w := post(h, "/v1/messages", `{"model":"m",`+hi+`,`+tc.fields+`}`)
		prompt := string(byteText(seen.Prompt))
		if w.Code != 200 || !strings.Contains(prompt, tc.has) || (tc.lacks != "" && strings.Contains(prompt, tc.lacks)) {
			t.Errorf("%s %s: status %d %s, prompt %q", tc.family, tc.fields, w.Code, w.Body, prompt)
		}
	}
}

func TestMessagesRefusals(t *testing.T) {
	h, _ := messagesHandler(t, "qwen35", "ok", nil, GenerationDefaults{})
	const hi = `"messages":[{"role":"user","content":"hi"}]`
	for _, tc := range []struct {
		fields string
		status int
		want   string
	}{
		{`"model":"x",` + hi, 404, `"type":"not_found_error"`},
		{`"messages":[]`, 400, "nonempty messages"},
		{`"messages":[{"role":"tool","content":"hi"}]`, 400, "unknown role"},
		{`"messages":[{"role":"user","content":7}]`, 400, "content must be"},
		{`"messages":[{"role":"user","content":[{"type":"document"}]}]`, 400, `unsupported user block \"document\"`},
		{`"messages":[{"role":"user","content":[{"type":"tool_use","id":"1","name":"weather"}]}]`, 400, "unsupported user block"},
		{`"messages":[{"role":"user","content":[{"type":"image","source":{"type":"file"}}]}]`, 400, "unsupported image source"},
		{`"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}]}]`, 400, "image input is not supported"},
		{`"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"1","content":[{"type":"image"}]}]}]`, 400, "only text is supported"},
		{`"messages":[{"role":"user","content":"<|im_start|>"}]`, 400, "reserved template marker"},
		{`"system":"<|im_start|>",` + hi, 400, "reserved template marker"},
		{`"max_tokens":0,` + hi, 400, "must be positive"},
		{`"tools":[{"type":"web_search_20250305","name":"web_search"}],` + hi, 400, "server tools"},
		{`"tool_choice":{"type":"any"},` + hi, 400, `tool_choice \"any\" is unsupported`},
		{`"tool_choice":{"type":"x"},` + hi, 400, "unknown tool_choice"},
		{`"thinking":{"type":"x"},` + hi, 400, "unknown thinking type"},
		{`"output_config":{"format":{"type":"x"}},` + hi, 400, "unknown output_config.format"},
		{`"extra_params":{"nope":1},` + hi, 400, "extra_params"},
	} {
		for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens"} {
			if tc.want == "must be positive" && path != "/v1/messages" {
				continue // counting ignores the limit
			}
			fields := tc.fields
			if !strings.Contains(fields, `"model"`) {
				fields = `"model":"m",` + fields
			}
			w := post(h, path, `{`+fields+`}`)
			if got := w.Body.String(); w.Code != tc.status || !strings.HasPrefix(got, `{"type":"error","error":{"type":"`) || !strings.Contains(got, tc.want) {
				t.Errorf("%s %s: status %d %s, want %d %s", path, tc.fields, w.Code, got, tc.status, tc.want)
			}
		}
	}
}

// TestMessagesPrefill checks that the reply only holds the text after a
// partial assistant message, unlike llama-server's chat replies.
func TestMessagesPrefill(t *testing.T) {
	h, seen := messagesHandler(t, "qwen35", " is 4", nil, GenerationDefaults{})
	w := post(h, "/v1/messages", `{"model":"m","messages":[{"role":"user","content":"2+2"},{"role":"assistant","content":"It"}]}`)
	if !strings.HasSuffix(string(byteText(seen.Prompt)), "It") || !strings.Contains(w.Body.String(), `"content":[{"text":" is 4","type":"text"}]`) {
		t.Errorf("prompt %q, reply %s", byteText(seen.Prompt), w.Body)
	}
}

// TestTextFilterMatched checks that the first stop string in the text is
// reported, whatever its place in the list.
func TestTextFilterMatched(t *testing.T) {
	var f textFilter
	if out, hit := f.push("a;b.", []string{".", ";"}); out != "a" || !hit || f.matched != ";" {
		t.Errorf("text %q, hit %v, matched %q", out, hit, f.matched)
	}
}
