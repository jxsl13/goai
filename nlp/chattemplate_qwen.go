package nlp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
)

const qwenThinkOpen = "<think>\n"
const qwenThinkClose = "\n</think>\n\n"

// qwen38Effort maps the Qwen3.8 template's reasoning effort levels to the
// system instruction it renders while thinking; medium renders none.
var qwen38Effort = map[string]string{
	"xhigh":  "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
	"medium": "",
	"low":    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}

func renderQwenChat(messages []ChatMessage, cfg chatRenderCfg, family string) (string, error) {
	classic := family == "qwen3"
	qwen38 := family == "qwen38"
	if len(messages) == 0 {
		return "", fmt.Errorf("nlp: %s: no messages provided", family)
	}
	thinking := family != "qwen35"
	if cfg.thinking != nil {
		thinking = *cfg.thinking
	}
	effort := cfg.effort
	if qwen38 {
		if effort == "" {
			effort = "xhigh"
		}
		// llama-server rejects a level the template does not list even with
		// thinking off, where the template itself would not check it.
		if _, ok := qwen38Effort[effort]; !ok {
			return "", fmt.Errorf("nlp: reasoning_effort %q is not supported by the %s template, supported levels: low, medium, xhigh", effort, family)
		}
	}
	lastQuery := len(messages) - 1
	foundQuery := false
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "user" {
			continue
		}
		content := messages[i].Content
		if !classic {
			content = qwenTrimSpace(content)
		}
		if !(strings.HasPrefix(content, "<tool_response>") && strings.HasSuffix(content, "</tool_response>")) {
			lastQuery, foundQuery = i, true
			break
		}
	}
	if !classic && !foundQuery {
		return "", fmt.Errorf("nlp: %s: no user query found", family)
	}
	var b strings.Builder
	if err := writeQwenSystem(&b, messages[0], cfg.tools, classic, qwen38, thinking, effort); err != nil {
		return "", err
	}
	for i, m := range messages {
		content := m.Content
		if !classic {
			content = qwenTrimSpace(content)
		}
		switch m.Role {
		case "system":
			if i == 0 {
				continue
			}
			if !classic {
				return "", fmt.Errorf("nlp: %s: system message must be first", family)
			}
			writeChatMLTurn(&b, m.Role, content)
		case "user":
			writeChatMLTurn(&b, m.Role, content)
		case "assistant":
			reasoning := ""
			if m.ReasoningContent != nil {
				reasoning = *m.ReasoningContent
			} else if !qwen38 {
				if before, _, ok := strings.Cut(content, "</think>"); ok {
					reasoning = strings.TrimRight(before, "\n")
					if start := strings.LastIndex(reasoning, "<think>"); start >= 0 {
						reasoning = reasoning[start+len("<think>"):]
					}
					reasoning = strings.TrimLeft(reasoning, "\n")
					content = strings.TrimLeft(content[strings.LastIndex(content, "</think>")+len("</think>"):], "\n")
				}
			}
			b.WriteString("<|im_start|>assistant\n")
			preserve := qwen38 && (cfg.preserve == nil || *cfg.preserve)
			includeThinking := preserve || (i > lastQuery && (!classic || i == len(messages)-1 || reasoning != ""))
			if includeThinking {
				if classic {
					reasoning = strings.Trim(reasoning, "\n")
				} else {
					reasoning = qwenTrimSpace(reasoning)
				}
				b.WriteString(qwenThinkOpen)
				b.WriteString(reasoning)
				b.WriteString(qwenThinkClose)
			}
			renderedContent := content
			if classic && includeThinking {
				renderedContent = strings.TrimLeft(content, "\n")
			}
			b.WriteString(renderedContent)
			if err := writeQwenToolCalls(&b, m.ToolCalls, content, classic, qwen38); err != nil {
				return "", err
			}
			b.WriteString(chatMLTurnEnd)
		case "tool":
			if (i == 0 && classic) || (i > 0 && messages[i-1].Role != "tool") {
				b.WriteString("<|im_start|>user")
			}
			b.WriteString("\n<tool_response>\n")
			b.WriteString(content)
			b.WriteString("\n</tool_response>")
			if i+1 == len(messages) || messages[i+1].Role != "tool" {
				b.WriteString(chatMLTurnEnd)
			}
		default:
			return "", fmt.Errorf("nlp: %s: unexpected message role %q", family, m.Role)
		}
	}
	if cfg.generationPrompt {
		b.WriteString("<|im_start|>assistant\n")
		if !thinking {
			b.WriteString(qwenThinkOpen + qwenThinkClose)
		} else if !classic {
			b.WriteString(qwenThinkOpen)
		}
	}
	return b.String(), nil
}

// renderQwen4Chat follows the template of the Qwen4 GGUF files. It always
// starts with a system turn that names the reasoning effort, and it keeps
// message text as it is. Tool results must be in the order of their calls.
func renderQwen4Chat(messages []ChatMessage, cfg chatRenderCfg) (string, error) {
	if len(messages) == 0 {
		return "", fmt.Errorf("nlp: qwen4: no messages provided")
	}
	effort := cfg.effort
	switch effort {
	case "", "xhigh", "high", "low", "off":
	default:
		return "", fmt.Errorf("nlp: reasoning_effort %q is not supported by the qwen4 template, supported levels: off, low, high, xhigh", effort)
	}
	if cfg.thinking != nil && effort != "" && *cfg.thinking == (effort == "off") {
		return "", fmt.Errorf("nlp: qwen4: thinking=%t conflicts with reasoning_effort %q", *cfg.thinking, effort)
	}
	if effort == "" {
		effort = "high"
		if cfg.thinking != nil && !*cfg.thinking {
			effort = "off"
		}
	}
	var b strings.Builder
	b.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(cfg.tools) > 0 {
		b.WriteString(qwen4ToolHeader)
		for i, tool := range cfg.tools {
			if err := writeQwenJSON(&b, tool); err != nil {
				return "", fmt.Errorf("nlp: Qwen tool %d: %w", i, err)
			}
			b.WriteByte('\n')
		}
		b.WriteString(qwen4ToolFooter)
	}
	b.WriteString(chatMLTurnEnd)
	keepFrom := 0 // reasoning of earlier replies is dropped
	if cfg.preserve != nil && !*cfg.preserve {
		for i, m := range messages {
			if m.Role == "user" {
				keepFrom = i
			}
		}
	}
	for i, m := range messages {
		switch m.Role {
		case "system", "developer":
			writeChatMLTurn(&b, "system", m.Content)
		case "user":
			writeChatMLTurn(&b, m.Role, m.Content)
		case "assistant":
			b.WriteString("<|im_start|>assistant\n<think>")
			if m.ReasoningContent != nil && i >= keepFrom {
				b.WriteString(qwenTrimSpace(*m.ReasoningContent))
			}
			b.WriteString("</think>")
			b.WriteString(qwenTrimSpace(m.Content))
			for _, call := range m.ToolCalls {
				b.WriteString("<tool_call>\n<function=" + call.Name + ">\n")
				if len(call.Arguments) > 0 {
					if err := writeQwenParameters(&b, call.Arguments, true); err != nil {
						return "", fmt.Errorf("nlp: Qwen arguments for %q: %w", call.Name, err)
					}
				}
				b.WriteString("</function>\n</tool_call>")
			}
			b.WriteString(chatMLTurnEnd)
		case "tool":
			writeChatMLTurn(&b, m.Role, m.Content+"\n")
		default:
			return "", fmt.Errorf("nlp: qwen4: unexpected message role %q", m.Role)
		}
	}
	if cfg.generationPrompt {
		b.WriteString("<|im_start|>assistant\n<think>")
		if effort == "off" {
			b.WriteString("</think>")
		}
	}
	return b.String(), nil
}

func qwenTrimSpace(s string) string {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
	})
}

func writeQwenSystem(b *strings.Builder, first ChatMessage, tools []json.RawMessage, classic, qwen38, thinking bool, effort string) error {
	system := ""
	if first.Role == "system" {
		system = first.Content
		if !classic {
			system = qwenTrimSpace(system)
		}
	}
	instructions := ""
	if qwen38 && thinking {
		instructions = qwen38Effort[effort]
	}
	if len(tools) == 0 {
		if instructions != "" && system != "" {
			system = instructions + "\n\n" + system
		} else if instructions != "" {
			system = instructions
		}
		if system != "" || (first.Role == "system" && !qwen38) {
			writeChatMLTurn(b, "system", system)
		}
		return nil
	}
	b.WriteString("<|im_start|>system\n")
	if classic {
		if first.Role == "system" {
			b.WriteString(system)
			b.WriteString("\n\n")
		}
		b.WriteString(qwen3ToolHeader)
	} else {
		if instructions != "" {
			b.WriteString(instructions)
			b.WriteString("\n\n")
		}
		b.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
	}
	for i, tool := range tools {
		b.WriteByte('\n')
		if err := writeQwenJSON(b, tool); err != nil {
			return fmt.Errorf("nlp: Qwen tool %d: %w", i, err)
		}
	}
	if classic {
		b.WriteString(qwen3ToolFooter)
	} else {
		b.WriteString(qwen35ToolFooter)
		if system != "" {
			b.WriteString("\n\n")
			b.WriteString(system)
		}
	}
	b.WriteString(chatMLTurnEnd)
	return nil
}

func writeQwenToolCalls(b *strings.Builder, calls []ChatToolCall, content string, classic, qwen38 bool) error {
	for i, call := range calls {
		if i > 0 || (classic && content != "") {
			b.WriteByte('\n')
		} else if !classic && qwenTrimSpace(content) != "" {
			b.WriteString("\n\n")
		}
		b.WriteString("<tool_call>\n")
		args := call.Arguments
		if len(args) == 0 {
			args = json.RawMessage("{}")
		}
		if classic {
			b.WriteString("{\"name\": ")
			writeQwenJSONString(b, call.Name)
			b.WriteString(", \"arguments\": ")
			if err := writeQwenJSON(b, args); err != nil {
				return fmt.Errorf("nlp: Qwen arguments for %q: %w", call.Name, err)
			}
			b.WriteByte('}')
		} else {
			b.WriteString("<function=")
			b.WriteString(call.Name)
			b.WriteString(">\n")
			if err := writeQwenParameters(b, args, qwen38); err != nil {
				return fmt.Errorf("nlp: Qwen arguments for %q: %w", call.Name, err)
			}
			b.WriteString("</function>")
		}
		b.WriteString("\n</tool_call>")
	}
	return nil
}

func writeQwenParameters(b *strings.Builder, arg json.RawMessage, qwen38 bool) error {
	d, err := qwenJSONDecoder(arg)
	if err != nil {
		return err
	}
	token, err := d.Token()
	if err != nil || token != json.Delim('{') {
		return fmt.Errorf("expected a JSON object")
	}
	for d.More() {
		name, err := d.Token()
		if err != nil {
			return err
		}
		value, err := d.Token()
		if err != nil {
			return err
		}
		b.WriteString("<parameter=")
		b.WriteString(name.(string))
		b.WriteString(">\n")
		switch v := value.(type) {
		case string:
			b.WriteString(v)
		case bool:
			if qwen38 {
				b.WriteString(strconv.FormatBool(v))
			} else if v {
				b.WriteString("True")
			} else {
				b.WriteString("False")
			}
		case nil:
			if qwen38 {
				b.WriteString("null")
			} else {
				b.WriteString("None")
			}
		default:
			if err := writeQwenJSONToken(b, d, v); err != nil {
				return err
			}
		}
		b.WriteString("\n</parameter>\n")
	}
	return nil
}

func qwenJSONDecoder(raw json.RawMessage) (*json.Decoder, error) {
	if !json.Valid(raw) {
		return nil, fmt.Errorf("invalid JSON")
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	return d, nil
}

func writeQwenJSON(b *strings.Builder, raw json.RawMessage) error {
	d, err := qwenJSONDecoder(raw)
	if err != nil {
		return err
	}
	token, err := d.Token()
	if err != nil {
		return err
	}
	return writeQwenJSONToken(b, d, token)
}

// The Transformers Jinja tojson filter preserves member order and Unicode, and
// uses Python's default separators. Go's compact JSON differs in all three.
func writeQwenJSONToken(b *strings.Builder, d *json.Decoder, token json.Token) error {
	switch v := token.(type) {
	case json.Delim:
		b.WriteByte(byte(v))
		first := true
		for d.More() {
			if !first {
				b.WriteString(", ")
			}
			first = false
			if v == '{' {
				key, err := d.Token()
				if err != nil {
					return err
				}
				writeQwenJSONString(b, key.(string))
				b.WriteString(": ")
			}
			child, err := d.Token()
			if err != nil {
				return err
			}
			if err := writeQwenJSONToken(b, d, child); err != nil {
				return err
			}
		}
		end, err := d.Token()
		if err != nil {
			return err
		}
		b.WriteByte(byte(end.(json.Delim)))
	case string:
		writeQwenJSONString(b, v)
	case json.Number:
		s := v.String()
		if strings.ContainsAny(s, ".eE") {
			f, err := v.Float64()
			if err != nil {
				return err
			}
			if abs := math.Abs(f); (abs > 0 && abs < 1e-4) || abs >= 1e16 {
				s = strconv.FormatFloat(f, 'e', -1, 64)
			} else {
				s = strconv.FormatFloat(f, 'f', -1, 64)
				if !strings.Contains(s, ".") {
					s += ".0"
				}
			}
		} else if s == "-0" {
			s = "0"
		}
		b.WriteString(s)
	case bool:
		b.WriteString(strconv.FormatBool(v))
	case nil:
		b.WriteString("null")
	}
	return nil
}

func writeQwenJSONString(b *strings.Builder, s string) {
	const hex = "0123456789abcdef"
	b.WriteByte('"')
	for i := 0; i < len(s); i++ {
		switch c := s[i]; c {
		case '"', '\\':
			b.WriteByte('\\')
			b.WriteByte(c)
		case '\b', '\f', '\n', '\r', '\t':
			b.WriteByte('\\')
			b.WriteByte(map[byte]byte{'\b': 'b', '\f': 'f', '\n': 'n', '\r': 'r', '\t': 't'}[c])
		default:
			if c < 0x20 {
				b.WriteString("\\u00")
				b.WriteByte(hex[c>>4])
				b.WriteByte(hex[c&0xf])
			} else {
				b.WriteByte(c)
			}
		}
	}
	b.WriteByte('"')
}

const qwen3ToolHeader = `# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>`

const qwen3ToolFooter = `
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>`

const qwen35ToolFooter = `
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>`

const qwen4ToolHeader = `

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
`

const qwen4ToolFooter = `</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>`
