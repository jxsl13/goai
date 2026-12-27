package serve

import (
	"context"
	"encoding/json"
	"slices"
)

// prefillToolTurn predicts the prompt that follows a tool call and offers the
// part of it that is known before the tool returns.
func (s *server) prefillToolTurn(req completionRequest, prepared generationRequest, reply message, serial uint64) {
	next, ok := s.nextToolPrompt(req, reply)
	if !ok || s.stats.requests.Load() != serial {
		return
	}
	// The engine still holds the prompt and the generated tokens. If the next
	// prompt continues them, only a few tokens of the template are missing.
	held := slices.Concat(prepared.batch.Prompt, *prepared.generated)
	if n := min(len(held), len(next)); slices.Equal(held[:n], next[:n]) {
		return
	}
	batch := prepared.batch
	batch.Prompt = next
	s.cfg.PrefillToolTurn(batch)
}

// nextToolPrompt renders the conversation with two different results for
// every call and returns the tokens that both prompts start with, so it needs
// no knowledge of the template.
func (s *server) nextToolPrompt(req completionRequest, reply message) ([]int, bool) {
	turn := inputMessage{Role: "assistant", ToolCalls: reply.ToolCalls, Content: json.RawMessage(`""`)}
	if reply.Content != nil {
		content, err := json.Marshal(*reply.Content)
		if err != nil {
			return nil, false
		}
		turn.Content = content
	}
	if reply.ReasoningContent != nil && *reply.ReasoningContent != "" {
		// Clients differ in whether they send the reasoning back. Follow
		// what this one did, and do not guess on its first turn.
		seen := false
		for _, m := range req.Messages {
			if m.Role == "assistant" {
				seen = true
				if m.ReasoningContent != nil && *m.ReasoningContent != "" {
					turn.ReasoningContent = reply.ReasoningContent
				}
			}
		}
		if !seen {
			return nil, false
		}
	}
	var prompts [2][]int
	for i, result := range []string{`"0"`, `"x"`} {
		next := req
		next.Messages = append(slices.Clone(req.Messages), turn)
		for _, call := range reply.ToolCalls {
			next.Messages = append(next.Messages, inputMessage{Role: "tool", ToolCallID: call.ID, Content: json.RawMessage(result)})
		}
		prompt, _, _, media, err := s.chatPrompt(context.Background(), next, &promptHints{})
		if err != nil || media != nil {
			return nil, false
		}
		if s.cfg.BOS != nil && (len(prompt) == 0 || prompt[0] != *s.cfg.BOS) {
			prompt = append([]int{*s.cfg.BOS}, prompt...)
		}
		prompts[i] = prompt
	}
	n := 0
	for n < min(len(prompts[0]), len(prompts[1])) && prompts[0][n] == prompts[1][n] {
		n++
	}
	return prompts[0][:n], n > 1
}
