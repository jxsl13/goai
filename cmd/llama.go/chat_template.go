package main

import (
	"fmt"
	"strings"

	"github.com/jxsl13/goai/nlp"
)

// looksLikeJinja reports template source rather than a family name.
func looksLikeJinja(s string) bool {
	return strings.Contains(s, "{%") || strings.Contains(s, "{{")
}

// chatTemplateOverride resolves --chat-template or --chat-template-file: a
// native family name, or Jinja source whose family llama.go detects as it
// does for the GGUF template. llama.go renders natively and never runs the
// Jinja itself.
func chatTemplateOverride(value string) (*nlp.ChatTemplate, error) {
	if !looksLikeJinja(value) {
		template, err := nlp.NewChatTemplate(value)
		if err != nil {
			return nil, fmt.Errorf("llama.go: --chat-template: %w", err)
		}
		return template, nil
	}
	template, err := nlp.DetectChatTemplate(value)
	if err != nil {
		// The detection error repeats the whole template; keep the message short.
		return nil, fmt.Errorf("llama.go: no native renderer matches the Jinja chat template; pass a family name to --chat-template instead")
	}
	return template, nil
}
