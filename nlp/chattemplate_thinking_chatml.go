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
	if len(cfg.tools) > 0 && family != "nemotron-h" {
		return "", fmt.Errorf("nlp: %s text renderer does not accept tool declarations", family)
	}
	var b strings.Builder
	system := ""
	if messages[0].Role == "system" {
		system = messages[0].Content
		messages = messages[1:]
	}
	if len(cfg.tools) > 0 {
		size := estChatSize(messages) + len(qwen35ToolFooter) + len(system)
		for _, tool := range cfg.tools {
			size += len(tool)
		}
		b.Grow(size)
		if err := writeNemotronSystem(&b, system, cfg.tools); err != nil {
			return "", err
		}
	} else {
		writeChatMLTurn(&b, "system", system)
	}

	lastUser := -1
	for i, m := range messages {
		if m.Role == "user" {
			lastUser = i
		}
	}
	for i, m := range messages {
		content := m.Content
		if m.Role == "tool" {
			if i == 0 || messages[i-1].Role != "tool" {
				b.WriteString("<|im_start|>user\n")
			}
			b.WriteString("<tool_response>\n")
			b.WriteString(content)
			b.WriteString("\n</tool_response>\n")
			if i+1 == len(messages) || messages[i+1].Role != "tool" {
				b.WriteString(chatMLTurnEnd)
			}
			continue
		}
		if m.Role == "assistant" {
			if len(m.ToolCalls) != 0 && family != "nemotron-h" {
				return "", fmt.Errorf("nlp: %s text renderer does not accept tool calls", family)
			}
			truncate := cfg.preserve == nil || !*cfg.preserve
			content = thinkingChatMLAssistantText(m, truncate && i < lastUser)
			if len(m.ToolCalls) > 0 {
				b.WriteString("<|im_start|>assistant\n")
				b.WriteString(content)
				b.WriteByte('\n')
				if err := writeQwenToolCalls(&b, m.ToolCalls, "", false, false); err != nil {
					return "", err
				}
				b.WriteByte('\n')
				b.WriteString(chatMLTurnEnd)
				continue
			}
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
	if truncateThinking && len(m.ToolCalls) > 0 {
		if end := strings.LastIndex(content, "</think>"); end >= 0 {
			content = content[end+len("</think>"):]
		} else if before, _, ok := strings.Cut(content, "<think>"); ok {
			content = before
		}
		return emptyThought + qwenTrimSpace(content)
	}
	if truncateThinking && strings.Contains(content, "<think>") {
		if end := strings.LastIndex(content, "</think>"); end >= 0 {
			content = emptyThought + content[end+len("</think>"):]
		}
	}
	return qwenTrimSpace(content)
}
