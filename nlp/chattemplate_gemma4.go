package nlp

import (
	"fmt"
	"strings"
)

func renderGemma4Chat(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	if len(cfg.tools) > 0 {
		return "", fmt.Errorf("nlp: Gemma 4 text chat does not support tool declarations")
	}
	var b strings.Builder
	b.Grow(estChatSize(messages))
	if !cfg.withoutBOS {
		b.WriteString("<bos>")
	}
	thinking := cfg.thinking != nil && *cfg.thinking
	hasSystem := len(messages) > 0 && (messages[0].Role == "system" || messages[0].Role == "developer")
	if thinking || hasSystem {
		b.WriteString("<|turn>system\n")
		if thinking {
			b.WriteString("<|think|>\n")
		}
		if hasSystem {
			if len(messages[0].ToolCalls) > 0 {
				return "", fmt.Errorf("nlp: Gemma 4 text chat does not support tool calls")
			}
			b.WriteString(strings.TrimSpace(messages[0].Content))
			messages = messages[1:]
		}
		b.WriteString("<turn|>\n")
	}

	lastUser := -1
	for i, m := range messages {
		if m.Role == "user" {
			lastUser = i
		}
	}
	for i, m := range messages {
		role := m.Role
		switch role {
		case "assistant":
			role = "model"
		case "user", "system", "developer":
		default:
			return "", fmt.Errorf("nlp: Gemma 4 text chat does not support role %q", role)
		}
		if len(m.ToolCalls) > 0 {
			return "", fmt.Errorf("nlp: Gemma 4 text chat does not support tool calls")
		}
		continuation := role == "model" && i > 0 && messages[i-1].Role == "assistant"
		if !continuation {
			b.WriteString("<|turn>")
			b.WriteString(role)
			b.WriteByte('\n')
		}
		if i > lastUser && m.ReasoningContent != nil && *m.ReasoningContent != "" {
			b.WriteString("<|channel>thought\n")
			b.WriteString(*m.ReasoningContent)
			b.WriteString("\n<channel|>")
		}
		content := m.Content
		if role == "model" {
			var visible strings.Builder
			for part := range strings.SplitSeq(content, "<channel|>") {
				text, _, _ := strings.Cut(part, "<|channel>")
				visible.WriteString(text)
			}
			content = visible.String()
		}
		b.WriteString(strings.TrimSpace(content))
		if role != "model" || i+1 == len(messages) || messages[i+1].Role != "assistant" {
			b.WriteString("<turn|>\n")
		}
	}
	if cfg.generationPrompt {
		b.WriteString("<|turn>model\n")
		if !thinking {
			b.WriteString("<|channel>thought\n<channel|>")
		}
	}
	return b.String(), nil
}
