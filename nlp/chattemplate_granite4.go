package nlp

import (
	"fmt"
	"strings"
)

// renderGranite4Text renders Granite 4.2 chat and its per-turn thinking blocks.
func renderGranite4Text(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	if len(messages) == 0 {
		return "", fmt.Errorf("nlp: granite4: no messages provided")
	}
	if len(cfg.tools) > 0 {
		return "", fmt.Errorf("nlp: granite4 text renderer does not accept tool declarations")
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
				return "", fmt.Errorf("nlp: granite4 text renderer does not accept tool calls")
			}
			truncate := cfg.preserve == nil || !*cfg.preserve
			content = granite4AssistantText(m, truncate && i < lastUser)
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

func granite4AssistantText(m ChatMessage, truncateThinking bool) string {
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
