package nlp_test

import (
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestQwenToolCallRoundTrip(t *testing.T) {
	data, err := os.ReadFile("testdata/chattemplate/qwen.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden map[string]string
	if err = json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	for family, wantRest := range map[string]string{"qwen3": "Checking.\n\n", "qwen35": "Checking.\n\n\n", "qwen38": "Checking.\n\n\n"} {
		t.Run(family, func(t *testing.T) {
			_, tail, ok := strings.Cut(golden[family+"_history_tools"], "Checking.")
			if !ok {
				t.Fatal("missing golden assistant turn")
			}
			expected, _, _ := strings.Cut(tail, "<|im_end|>")
			calls, rest, err := nlp.ParseToolCalls(family, "Checking."+expected)
			if err != nil || len(calls) != 2 || rest != wantRest {
				t.Fatalf("calls=%+v rest=%q error=%v", calls, rest, err)
			}
			// Qwen3 keeps the emitted JSON text; the XML families build it and escape '<'.
			place := `Köln \u003c3`
			if family == "qwen3" {
				place = "Köln <3"
			}
			if calls[0].Name != "weather" || string(calls[0].Arguments) != `{"place":"`+place+`","options":[true,{"z":1e-05,"a":1.0}],"cached":false,"units":null}` ||
				calls[1].Name != "clock" || string(calls[1].Arguments) != "{}" {
				t.Fatalf("unexpected calls: %+v", calls)
			}
			tpl, err := nlp.NewChatTemplate(family)
			if err != nil {
				t.Fatal(err)
			}
			rendered, err := tpl.Render([]nlp.ChatMessage{{Role: "user", Content: "Forecast?"}, {Role: "assistant", Content: "Checking.", ToolCalls: calls}})
			if err != nil {
				t.Fatal(err)
			}
			_, tail, ok = strings.Cut(rendered, "Checking.")
			got, _, _ := strings.Cut(tail, "<|im_end|>")
			if !ok || got != expected {
				t.Fatalf("round trip differs\ngot  %q\nwant %q", got, expected)
			}
		})
	}
}

// These call bodies were rendered by the official Qwen4 compatibility and
// Gemma 4 chat templates for the same two-call assistant turn. The templates
// differ in parameter spelling and member ordering.
const qwen4ToolGolden = `<tool_call>
<function=read>
<parameter=region>
75001
</parameter>
<parameter=limit>
3
</parameter>
<parameter=options>
{"include": true, "paths": ["a<b", "</span>"], "offset": null}
</parameter>
</function>
</tool_call><tool_call>
<function=status>
</function>
</tool_call>`
const gemma4ToolGolden = `<|tool_call>call:read{limit:3,options:{include:true,offset:null,paths:[<|"|>a<b<|"|>,<|"|></span><|"|>]},region:<|"|>75001<|"|>}<tool_call|><|tool_call>call:status{}<tool_call|>`

func TestToolCallFamilyGoldens(t *testing.T) {
	tools := json.RawMessage(`{"type":"function","function":{"name":"read","parameters":{"properties":{"region":{"type":"string"},"limit":{"type":"integer"},"options":{"type":"object"}}}}}`)
	for _, tc := range []struct {
		family, text, args string
		tools              []json.RawMessage
	}{
		{"qwen4", qwen4ToolGolden, `{"region":"75001","limit":3,"options":{"include":true,"paths":["a<b","</span>"],"offset":null}}`, []json.RawMessage{tools}},
		{"gemma4", gemma4ToolGolden, `{"limit":3,"options":{"include":true,"offset":null,"paths":["a\u003cb","\u003c/span\u003e"]},"region":"75001"}`, nil},
	} {
		t.Run(tc.family, func(t *testing.T) {
			calls, rest, err := nlp.ParseToolCalls(tc.family, "Prefix. "+tc.text+" Suffix.", tc.tools...)
			if err != nil || rest != "Prefix.  Suffix." || len(calls) != 2 {
				t.Fatalf("calls=%+v rest=%q error=%v", calls, rest, err)
			}
			if calls[0].Name != "read" || string(calls[0].Arguments) != tc.args || calls[1].Name != "status" || string(calls[1].Arguments) != "{}" {
				t.Fatalf("unexpected calls: %+v", calls)
			}
		})
	}
	plain, _, err := nlp.ParseToolCalls("qwen4", qwen4ToolGolden)
	var args map[string]any
	if err != nil || len(plain) != 2 || json.Unmarshal(plain[0].Arguments, &args) != nil || args["limit"] != "3" {
		t.Fatalf("Qwen4 without schemas: %+v, %v", plain, err)
	}
}

func TestToolCallNestedAndTruncated(t *testing.T) {
	complete := "<tool_call><function=read><parameter=empty>\n</parameter><parameter=source>\r\n\n<main>go</main>\n\r\n</parameter></function></tool_call>"
	thought := "<think>Example: " + complete + "</think>"
	trunc := `<tool_call><function=run><parameter=query>partial`
	calls, rest, err := nlp.ParseToolCalls("qwen35", thought+complete+"\n"+trunc)
	if err == nil || len(calls) != 1 || rest != thought+"\n"+trunc {
		t.Fatalf("calls=%+v rest=%q error=%v", calls, rest, err)
	}
	var args map[string]string
	if err := json.Unmarshal(calls[0].Arguments, &args); err != nil || !reflect.DeepEqual(args, map[string]string{"empty": "", "source": "\n<main>go</main>\n"}) {
		t.Fatalf("arguments=%v error=%v", args, err)
	}
	for _, tc := range []struct{ family, text string }{
		{"qwen35", "text <tool_call"},
		{"qwen35", "<tool_call><function=f><parameter=x>1</parameter><parameter=x>2</parameter></function></tool_call>"},
		{"qwen38", "<tool_call><function=f><tool_call><function=g></function></tool_call></function></tool_call>"},
		{"gemma4", `<|tool_call>call:f{x:<|"|>incomplete`},
		{"gemma4", "<|tool_call>call:f{x:" + strings.Repeat("[", 130) + "0" + strings.Repeat("]", 130) + "}<tool_call|>"},
		{"qwen3", `<tool_call>{"name": "f", "arguments": {"x": 1}}`},
		{"qwen3", `<tool_call>{"name": "f", "arguments": {"x": 1</tool_call>`},
		{"qwen3", `<tool_call>{"arguments": {}}</tool_call>`},
		{"qwen3", `<tool_call>{"name": "f", "arguments": [1]}</tool_call>`},
		{"qwen3", `<tool_call>{"name": "f", "arguments": "not json"}</tool_call>`},
	} {
		if calls, rest, err := nlp.ParseToolCalls(tc.family, tc.text); err == nil || len(calls) != 0 || rest != tc.text {
			t.Fatalf("%s malformed call: calls=%+v rest=%q error=%v", tc.family, calls, rest, err)
		}
	}
}

func TestToolCallGrammar(t *testing.T) {
	for _, tc := range []struct{ family, valid, wrong string }{
		{"qwen3", "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": [1, {\"y\": null}]}}\n</tool_call>", "<tool_call>{\"name\": \"f\"}</tool_call>"},
		{"qwen35", "<tool_call><function=f><parameter=src>\nfunc[T < 2]\n<x>hi</x>\n</parameter></function></tool_call>", "<tool_call><function=f></tool_call>"},
		{"qwen38", "<tool_call><function=f><parameter=x>\n</parameter></function></tool_call>", "<tool_call><parameter=x>2</parameter></tool_call>"},
		{"nemotron-h", "<tool_call><function=f><parameter=x>True</parameter></function></tool_call>", "<tool_call><function=f></tool_call>"},
		{"qwen4", qwen4ToolGolden, "<tool_call><function=f><parameter=x>value</function></tool_call>"},
		{"gemma4", gemma4ToolGolden, "<|tool_call>call:f{x:[1,2}}<tool_call|>"},
	} {
		t.Run(tc.family, func(t *testing.T) {
			source, err := nlp.ToolCallGrammar(tc.family)
			if err != nil {
				t.Fatal(err)
			}
			g, err := nlp.NewGrammarGuide(source, []string{tc.valid, tc.valid[:len(tc.valid)-1], tc.wrong})
			if err != nil {
				t.Fatal(err)
			}
			root := g.Start()
			if !g.Accepting(g.Advance(root, 0)) || g.Accepting(g.Advance(root, 1)) || g.Accepting(g.Advance(root, 2)) {
				t.Fatal("grammar accepted invalid calls or rejected the complete call")
			}
		})
	}
}

func FuzzParseToolCalls(f *testing.F) {
	f.Add(qwen4ToolGolden)
	f.Add(`<tool_call>{"name": "f", "arguments": "{\"a\": 1}"}</tool_call>`)
	f.Add(gemma4ToolGolden)
	f.Add("<tool_call><function=x><parameter=y></parameter>")
	f.Add(`<|tool_call>call:x{k:[<|"|>a<|"|>,{y:null}]}<tool_call|>`)
	f.Fuzz(func(t *testing.T, text string) {
		for _, family := range []string{"qwen3", "qwen35", "qwen38", "qwen4", "gemma4", "nemotron-h"} {
			calls, rest, _ := nlp.ParseToolCalls(family, text)
			if len(calls) == 0 && rest != text {
				t.Fatal("discarded text without a parsed call")
			}
			if len(rest) > len(text) {
				t.Fatal("rest grew")
			}
			for _, call := range calls {
				if call.Name == "" || !json.Valid(call.Arguments) || call.Arguments[0] != '{' {
					t.Fatalf("invalid structured call: %+v", call)
				}
			}
		}
	})
}

func ExampleParseToolCalls() {
	calls, _, err := nlp.ParseToolCalls("qwen35", "<tool_call><function=read><parameter=path>README.md</parameter></function></tool_call>")
	if err != nil {
		panic(err)
	}
	fmt.Println(calls[0].Name, string(calls[0].Arguments))
	// Output: read {"path":"README.md"}
}

func ExampleToolCallGrammar() {
	grammar, err := nlp.ToolCallGrammar("qwen35")
	if err != nil {
		panic(err)
	}
	token := "<tool_call><function=clock></function></tool_call>"
	guide, err := nlp.NewGrammarGuide(grammar, []string{token})
	if err != nil {
		panic(err)
	}
	fmt.Println(guide.Accepting(guide.Advance(guide.Start(), 0)))
	// Output: true
}

func TestQwen3ToolCallVariants(t *testing.T) {
	// Arguments arrive as an object, as a JSON string holding one, or not at all.
	text := `<think>Maybe <tool_call>{"name": "no"}</tool_call></think>Sure.<tool_call>
{"name": "read", "arguments": "{\"path\": \"a.go\"}"}
</tool_call><tool_call>{"name": "status"}</tool_call>`
	calls, rest, err := nlp.ParseToolCalls("qwen3", text)
	if err != nil || len(calls) != 2 || rest != `<think>Maybe <tool_call>{"name": "no"}</tool_call></think>Sure.` {
		t.Fatalf("calls=%+v rest=%q error=%v", calls, rest, err)
	}
	if calls[0].Name != "read" || string(calls[0].Arguments) != `{"path":"a.go"}` || calls[1].Name != "status" || string(calls[1].Arguments) != "{}" {
		t.Fatalf("unexpected calls: %+v", calls)
	}
}
