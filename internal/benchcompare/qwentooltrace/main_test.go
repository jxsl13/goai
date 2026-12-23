package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// A tokenizer with one merge is enough to catch subtracting independently
// tokenized byte lengths at the generation boundary.
func mergeNewlines(text string) []int {
	var out []int
	for len(text) > 0 {
		if strings.HasPrefix(text, "\n\n") {
			out = append(out, 256)
			text = text[2:]
		} else {
			out = append(out, int(text[0]))
			text = text[1:]
		}
	}
	return out
}

func TestRecordedToolBoundary(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	r := replay{template: tpl, tokenize: mergeNewlines}
	const trace = `{"messages":[
	  {"role":"user","content":"Find the file."},
	  {"role":"assistant","content":"","reasoning_content":"Look in src.",
	   "tool_calls":[{"function":{"name":"bash","arguments":"{\"command\":\"ls src\"}"}}],
	   "extra":{"timestamp":10,"response":{"usage":{"prompt_tokens":12},"choices":[{"finish_reason":"tool_calls","message":{"reasoning_content":"Look in src."}}]}}},
	  {"role":"tool","content":"output","extra":{"timestamp":10.25}},
	  {"role":"assistant","content":"Done.","extra":{"response":{"usage":{"prompt_tokens":15}}}},
	  {"role":"user","content":"Thanks."},{"role":"assistant","content":"Welcome."}
	]}`
	var buf bytes.Buffer
	if err := r.session(strings.NewReader(trace), "fixture", 24, json.NewEncoder(&buf)); err != nil {
		t.Fatal(err)
	}
	var o observation
	if err := json.Unmarshal(buf.Bytes(), &o); err != nil {
		t.Fatal(err)
	}
	if o.PriorRecorded != 12 || o.NextRecorded != 15 || o.ToolSeconds == nil || *o.ToolSeconds != 0.25 || !o.ReturnedThought {
		t.Fatalf("recorded fields: %+v", o)
	}
	if o.SharedPriorTokens != o.PriorRendered-1 || o.NextRetained <= o.NextOmitted || o.KnownPrefixTokens <= o.SharedPriorTokens {
		t.Fatalf("rendered boundary: %+v", o)
	}
	if o.AnswerBodyTokens <= 0 || o.KnownPrefixTokens >= o.NextOmitted {
		t.Fatalf("tool result included or assistant body missing: %+v", o)
	}
}
