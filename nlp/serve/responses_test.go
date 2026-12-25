package serve

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

const responsesTool = `"tools":[{"type":"function","name":"weather","description":"d","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}}}},{"type":"web_search"},{"type":"custom","name":"patch"}]`

// TestResponsesPrompt checks that a Responses request renders the same prompt
// as the chat request it stands for.
func TestResponsesPrompt(t *testing.T) {
	h, seen := messagesHandler(t, "qwen35", "ok", nil, GenerationDefaults{})
	const chatTools = `"tools":[{"type":"function","function":{"name":"weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	for _, tc := range []struct{ name, responses, chat string }{
		{"text", `"input":"hi"`, `"messages":[{"role":"user","content":"hi"}]`},
		{"system messages",
			`"instructions":"a","input":[{"role":"developer","content":"b"},{"type":"message","role":"system","content":[{"type":"input_text","text":"c"}]},{"role":"user","content":[{"type":"input_text","text":"d"},{"type":"input_text","text":"e"}]}]`,
			`"messages":[{"role":"system","content":"a\n\nb\n\nc"},{"role":"user","content":"de"}]`},
		{"tool turn with results out of order",
			responsesTool + `,"input":[{"role":"user","content":"q"},{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"t"}]},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"x"}]},
			{"type":"function_call","call_id":"1","name":"weather","arguments":"{\"city\":\"Bonn\"}"},{"type":"function_call","call_id":"2","name":"weather","arguments":"{}"},
			{"type":"function_call_output","call_id":"2","output":[{"type":"input_text","text":"r2"}]},{"type":"function_call_output","call_id":"1","output":"r1"},{"role":"user","content":"next"}]`,
			chatTools + `,"messages":[{"role":"user","content":"q"},{"role":"assistant","reasoning_content":"t","content":"x","tool_calls":[{"id":"1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Bonn\"}"}},{"id":"2","type":"function","function":{"name":"weather","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"1","content":"r1"},{"role":"tool","tool_call_id":"2","content":"r2"},{"role":"user","content":"next"}]`},
		{"encrypted reasoning and refusal",
			`"input":[{"role":"user","content":"q"},{"type":"reasoning","summary":[],"encrypted_content":"x"},{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"no"}]},{"role":"user","content":"why"}]`,
			`"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"no"},{"role":"user","content":"why"}]`},
		{"call without arguments",
			responsesTool + `,"input":[{"role":"user","content":"q"},{"type":"function_call","call_id":"1","name":"weather"},{"type":"function_call_output","call_id":"1","output":"r"},{"type":"function_call","call_id":"2","name":"weather","arguments":""},{"type":"function_call_output","call_id":"2","output":"r"}]`,
			chatTools + `,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"1","content":"r"},{"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"weather","arguments":"{}"}}]},{"role":"tool","tool_call_id":"2","content":"r"}]`},
		{"thinking off", `"reasoning":{"effort":"none"},"input":"hi"`, `"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]`},
	} {
		if w := post(h, "/v1/chat/completions", `{"model":"m",`+tc.chat+`}`); w.Code != 200 {
			t.Fatalf("%s: chat status %d %s", tc.name, w.Code, w.Body)
		}
		want := string(byteText(seen.Prompt))
		for _, path := range []string{"/responses", "/v1/responses"} {
			if w := post(h, path, `{"model":"m",`+tc.responses+`}`); w.Code != 200 {
				t.Errorf("%s: status %d %s", tc.name, w.Code, w.Body)
			} else if got := string(byteText(seen.Prompt)); got != want {
				t.Errorf("%s: prompt\n%s\nwant\n%s", tc.name, got, want)
			}
		}
		if got, want := post(h, "/v1/responses/input_tokens", `{"model":"m",`+tc.responses+`}`).Body.String(), `{"input_tokens":`+jsonNumber(len(want))+`,"object":"response.input_tokens"}`; strings.TrimSpace(got) != want {
			t.Errorf("%s: count %s, want %s", tc.name, got, want)
		}
	}
}

// responsesReply is the part of a response object that the tests check.
type responsesReply struct {
	Object, Status, Model string
	Error                 *struct{ Code, Message string }
	Incomplete            *struct{ Reason string } `json:"incomplete_details"`
	Output                []map[string]any
	Usage                 *struct {
		Input   int `json:"input_tokens"`
		Output  int `json:"output_tokens"`
		Total   int `json:"total_tokens"`
		Details struct {
			Cached int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	}
}

// summary lists the items as "type status text", without their IDs.
func (r responsesReply) summary() string {
	var out []string
	for _, item := range r.Output {
		text, _ := item["arguments"].(string)
		if parts, _ := item["content"].([]any); len(parts) == 1 {
			text = parts[0].(map[string]any)["text"].(string)
		}
		out = append(out, item["type"].(string)+" "+item["status"].(string)+" "+text)
	}
	return r.Status + ": " + strings.Join(out, "|")
}

// TestResponsesReply checks whole and streamed replies. Both must describe
// the same output, and the stream must follow the documented event order.
func TestResponsesReply(t *testing.T) {
	const added, part, text = "output_item.added|content_part.added|", "content_part.done|output_item.done|", "output_text.delta|output_text.done|"
	for _, tc := range []struct{ name, reply, fields, want, events string }{
		{"text", "ok", `"max_output_tokens":9`, "completed: message completed ok", added + text + part + "completed"},
		{"limit", "long", `"max_output_tokens":2`, "incomplete: message incomplete lo", added + text + part + "incomplete"},
		{"limit in thought", "long", `"max_output_tokens":2,"reasoning":{"effort":"high"}`, "incomplete: reasoning incomplete lo", added + "reasoning_text.delta|reasoning_text.done|" + part + "incomplete"},
		{"empty", "", `"max_output_tokens":9`, "completed: ", "completed"},
		{"thinking", "why</think>\n\nok", `"reasoning":{"effort":"high"}`, "completed: reasoning completed why|message completed ok",
			added + "reasoning_text.delta|reasoning_text.done|" + part + added + text + part + "completed"},
		{"tool", weatherReply, responsesTool, `completed: message completed Let me look.|function_call completed {"city":"Bonn"}`,
			added + text + part + "output_item.added|function_call_arguments.delta|function_call_arguments.done|output_item.done|completed"},
	} {
		h, seen := messagesHandler(t, "qwen35", tc.reply, nil, GenerationDefaults{EnableThinking: new(false)})
		var whole responsesReply
		w := post(h, "/v1/responses", `{"model":"m","input":"hi",`+tc.fields+`}`)
		if err := json.Unmarshal(w.Body.Bytes(), &whole); err != nil || w.Code != 200 {
			t.Fatalf("%s: status %d %s", tc.name, w.Code, w.Body)
		}
		if got := whole.summary(); got != tc.want || whole.Object != "response" || whole.Model != "m" {
			t.Errorf("%s: %s, want %s", tc.name, got, tc.want)
		}
		if u := whole.Usage; u.Input != len(seen.Prompt) || u.Details.Cached != 3 || u.Total != u.Input+u.Output {
			t.Errorf("%s: usage %+v", tc.name, *u)
		}
		if (whole.Incomplete != nil) != (whole.Status == "incomplete") {
			t.Errorf("%s: incomplete_details %v", tc.name, whole.Incomplete)
		}

		w = post(h, "/v1/responses", `{"model":"m","stream":true,"input":"hi",`+tc.fields+`}`)
		events, last := responsesEvents(t, w.Body.String())
		if want := "created|in_progress|" + tc.events; events != want {
			t.Errorf("%s: events\n%s\nwant\n%s", tc.name, events, want)
		}
		if last.summary() != tc.want {
			t.Errorf("%s: streamed %s, want %s", tc.name, last.summary(), tc.want)
		}
	}
}

// responsesEvents returns the event names, with repeated deltas joined, and
// the last response object. It checks the framing, that items keep their ID
// and index, and that the deltas add up to the finished text.
func responsesEvents(t *testing.T, body string) (string, responsesReply) {
	t.Helper()
	var names []string
	var last responsesReply
	text, open := "", ""
	items := 0
	for i, frame := range strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		name, data, _ := strings.Cut(strings.TrimPrefix(frame, "event: "), "\ndata: ")
		var e struct {
			Type      string
			Sequence  int    `json:"sequence_number"`
			Index     int    `json:"output_index"`
			ItemID    string `json:"item_id"`
			Item      struct{ ID string }
			Delta     string
			Text      *string
			Arguments *string
			Response  *responsesReply
		}
		if err := json.Unmarshal([]byte(data), &e); err != nil || e.Type != name || e.Sequence != i {
			t.Fatalf("bad frame %d %q", i, frame)
		}
		name = strings.TrimPrefix(name, "response.")
		switch {
		case e.Response != nil:
			last = *e.Response
		case e.Index != items || (open != "" && e.ItemID+e.Item.ID != open):
			t.Errorf("event %s is not for item %d %s", frame, items, open)
		}
		switch name {
		case "output_item.added":
			open, text = e.Item.ID, ""
		case "output_item.done":
			open = ""
			items++
		}
		text += e.Delta
		for _, done := range []*string{e.Text, e.Arguments} {
			if done != nil && *done != text {
				t.Errorf("done text %q, deltas %q", *done, text)
			}
		}
		if len(names) == 0 || names[len(names)-1] != name {
			names = append(names, name)
		}
	}
	return strings.Join(names, "|"), last
}

func TestResponsesFailure(t *testing.T) {
	h, _ := messagesHandler(t, "chatml", "ok", errors.New("broken"), GenerationDefaults{})
	w := post(h, "/v1/responses", `{"model":"m","stream":true,"input":"hi"}`)
	events, last := responsesEvents(t, w.Body.String())
	if !strings.HasSuffix(events, "output_text.delta|failed") || last.Status != "failed" || last.Error == nil || last.Error.Message != "broken" {
		t.Errorf("events %s, response %+v", events, last)
	}
}

func TestResponsesRefusals(t *testing.T) {
	h, _ := messagesHandler(t, "qwen35", "ok", nil, GenerationDefaults{})
	for _, tc := range []struct{ fields, want string }{
		{`"store":true`, "input is required"},
		{`"input":7`, "input must be"},
		{`"input":[]`, "nonempty messages"},
		{`"input":"<|im_start|>"`, "reserved template marker"},
		{`"instructions":"<|im_start|>","input":"hi"`, "reserved template marker"},
		{`"input":"hi","previous_response_id":"r"`, "not stored"},
		{`"input":"hi","conversation":"c"`, "not stored"},
		{`"input":"hi","background":true`, "not stored"},
		{`"input":[{"type":"item_reference","id":"1"}]`, `items of type \"item_reference\"`},
		{`"input":[{"role":"tool","content":"x"}]`, "unknown role"},
		{`"input":[{"role":"user","content":[{"type":"input_file"}]}]`, "unsupported content part"},
		{`"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]`, "image input is not supported"},
		{`"input":[{"role":"system","content":[{"type":"input_image","image_url":"x"}]}]`, "unsupported content part"},
		{`"input":"hi","tool_choice":"required"`, "tool_choice required"},
		{`"input":"hi","tools":7`, "tools:"},
		{`"input":"hi","extra_params":{"nope":1}`, "extra_params"},
	} {
		w := post(h, "/v1/responses", `{"model":"m",`+tc.fields+`}`)
		if w.Code != 400 || !strings.Contains(w.Body.String(), tc.want) {
			t.Errorf("%s: status %d %s, want %s", tc.fields, w.Code, w.Body, tc.want)
		}
	}
	if w := post(h, "/v1/responses", `{"model":"m","input":"hi","text":{"format":{"type":"grammar"}}}`); w.Code != 400 {
		t.Errorf("unknown text format: status %d", w.Code)
	}
	if w := post(h, "/v1/responses/input_tokens", `{"model":"x","input":"hi"}`); w.Code != 404 {
		t.Errorf("unknown model: status %d", w.Code)
	}
}
