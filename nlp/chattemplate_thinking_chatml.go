package nlp

import (
	"fmt"
	"strings"
)

// Granite 4.2 and Nemotron Nano 4B share the same text turns and
// per-turn thinking blocks. Their tool formats differ.
func renderThinkingChatML(messages []ChatMessage, cfg chatRenderCfg, family string) (string, error) {
	if len(messages) == 0 {
		return "", fmt.Errorf("nlp: %s: no messages provided", family)
	}
	if len(cfg.tools) > 0 {
		return "", fmt.Errorf("nlp: %s text renderer does not accept tool declarations", family)
	}
	var b strings.Builder
	system := ""
	if messages[0].Role == "system" {
		system = messages[0].Content
		messages = messages[1:]
	}
	writeChatMLTurn(&b, "system", system)

	lastUser := -1
	for i, m := range messages {
		if m.Role == "user" {
			lastUser = i
		}
	}
	for i, m := range messages {
		content := m.Content
		if m.Role == "assistant" {
			if len(m.ToolCalls) != 0 {
				return "", fmt.Errorf("nlp: %s text renderer does not accept tool calls", family)
			}
			truncate := cfg.preserve == nil || !*cfg.preserve
			content = thinkingChatMLAssistantText(m, truncate && i < lastUser)
		}
		writeChatMLTurn(&b, m.Role, content)
	}
	if cfg.generationPrompt {
		b.WriteString("<|im_start|>assistant\n")
		if cfg.thinking == nil || *cfg.thinking {
			b.WriteString("<think>\n")
		} else {
			b.WriteString("<think></think>")
		}
	}
	return b.String(), nil
}

func thinkingChatMLAssistantText(m ChatMessage, truncateThinking bool) string {
	content := m.Content
	const emptyThought = "<think></think>"
	if m.ReasoningContent != nil && qwenTrimSpace(*m.ReasoningContent) != "" {
		content = "<think>\n" + *m.ReasoningContent + "\n</think>\n" + content
	} else if !strings.Contains(content, "<think>") && !strings.Contains(content, "</think>") {
		content = emptyThought + content
	}
	if truncateThinking && strings.Contains(content, "<think>") {
		if end := strings.LastIndex(content, "</think>"); end >= 0 {
			content = emptyThought + content[end+len("</think>"):]
		}
	}
	return qwenTrimSpace(content)
}
