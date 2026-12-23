package serve

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/jxsl13/goai/nlp"
)

// sharedPrefixBytes is the shortest rendered system prompt worth marking.
// Decoders keep recurrent checkpoints hundreds of tokens apart.
const sharedPrefixBytes = 1024

type tokenizedPrefix struct {
	text   string
	tokens int
}

// sharedPrefix returns how many tokens of a rendered chat belong to its system
// prompt and tool declarations, which a new conversation with the same
// client starts with. It renders them again before a stand-in message and
// takes what both texts share, so it needs no knowledge of the template.
// A request that continues a reply cannot be rendered this way and has none.
func (s *server) sharedPrefix(messages []nlp.ChatMessage, tools []json.RawMessage, text string, options []nlp.ChatRenderOption) int {
	var head []nlp.ChatMessage
	if messages[0].Role == "system" {
		head = messages[:1]
	}
	if len(text) < sharedPrefixBytes || len(head) == 0 && len(tools) == 0 {
		return 0
	}
	probe, err := s.cfg.Template.Render(append(head[:len(head):len(head)], nlp.ChatMessage{Role: "user", Content: "\x00"}), options...)
	if err != nil {
		return 0
	}
	n := 0
	for n < len(probe) && n < len(text) && probe[n] == text[n] {
		n++
	}
	for n > 0 && n < len(text) && !utf8.RuneStart(text[n]) {
		n--
	}
	if n < sharedPrefixBytes {
		return 0
	}
	// Every turn of a conversation repeats the same prefix.
	last := s.systemPrompt.Load()
	if last == nil || last.text != text[:n] {
		// The first token of the next message can absorb the last one here.
		last = &tokenizedPrefix{text[:n], max(0, len(s.cfg.Tokenizer.EncodeSpecial(text[:n]))-1)}
		s.systemPrompt.Store(last)
	}
	return last.tokens
}
