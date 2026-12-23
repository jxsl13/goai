package serve

import (
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// Qwen4's template refuses an effort level while thinking is off. A level that
// only the server's defaults set must not block such a request.
func TestRequestThinkingDropsDefaultEffort(t *testing.T) {
	tpl, err := nlp.DetectChatTemplate("<|im_start|> Conflicting thinking settings Reasoning effort is set to <function={function-name}>")
	if err != nil {
		t.Fatal(err)
	}
	var req completionRequest
	req.ChatTemplateKwargs = &chatTemplateKwargs{EnableThinking: new(false)}
	enabled, effort, err := requestThinking(req, tpl, nil, "low")
	if err != nil || enabled == nil || *enabled || effort != "" {
		t.Fatalf("thinking %v, effort %q, error %v", enabled, effort, err)
	}
	req.ReasoningEffort = new("low")
	if _, effort, _ = requestThinking(req, tpl, nil, ""); effort != "low" {
		t.Fatalf("requested effort became %q", effort)
	}
}
