package nlp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"
)

const (
	qwenToolOpen   = "<tool_call>"
	qwenToolClose  = "</tool_call>"
	gemmaToolOpen  = "<|tool_call>"
	gemmaToolClose = "<tool_call|>"
	gemmaToolQuote = `<|"|>`
)

type toolCallSyntax struct {
	open, thinkOpen, thinkClose string
	gemma                       bool
	json                        bool // classic Qwen3: one JSON object per call
}

func toolSyntax(family string) (toolCallSyntax, error) {
	switch family {
	case "qwen3":
		return toolCallSyntax{open: qwenToolOpen, thinkOpen: "<think>", thinkClose: "</think>", json: true}, nil
	case "qwen35", "qwen38", "qwen4", "nemotron-h":
		return toolCallSyntax{open: qwenToolOpen, thinkOpen: "<think>", thinkClose: "</think>"}, nil
	case "gemma4":
		return toolCallSyntax{open: gemmaToolOpen, thinkOpen: "<|channel>thought", thinkClose: "<channel|>", gemma: true}, nil
	default:
		return toolCallSyntax{}, fmt.Errorf("nlp: unsupported tool call family %q", family)
	}
}

// ParseToolCalls extracts tool calls from one generated assistant response.
// It supports qwen3, qwen35, qwen38, qwen4, nemotron-h, and gemma4. Qwen3 calls are a JSON
// object {"name": ..., "arguments": {...}} between <tool_call> tags. Calls and JSON object members
// retain their emitted order. Other response text is returned verbatim.
// A malformed or truncated call returns an error and leaves that call and the
// unparsed suffix in the returned text. Earlier complete calls are retained.
//
// Optional tools are function declarations of the kind accepted by [WithChatTools].
// Their parameter types disambiguate bare Qwen values such as a numeric postal
// code. Without a declaration Qwen4 preserves parameter text as strings, and
// Nemotron-H, Qwen3.5 and Qwen3.8 infer JSON types from unquoted non-string literals.
// A value that cannot be converted to a declared type is preserved as text.
func ParseToolCalls(family, text string, tools ...json.RawMessage) ([]ChatToolCall, string, error) {
	syntax, err := toolSyntax(family)
	if err != nil {
		return nil, text, err
	}
	var types map[string]map[string]string
	var calls []ChatToolCall
	var rest strings.Builder
	for left := text; ; {
		start := nextToolCall(left, syntax)
		if start < 0 {
			// A partial opener is meaningful once all but its closing angle bracket arrived.
			if strings.HasSuffix(left, syntax.open[:len(syntax.open)-1]) {
				rest.WriteString(left)
				return calls, rest.String(), fmt.Errorf("nlp: incomplete %s tool call opener", family)
			}
			if len(calls) == 0 {
				return nil, text, nil
			}
			rest.WriteString(left)
			return calls, rest.String(), nil
		}
		rest.WriteString(left[:start])
		var c ChatToolCall
		var suffix string
		body := left[start+len(syntax.open):]
		if syntax.gemma {
			c, suffix, err = parseGemmaToolCall(body)
		} else if syntax.json {
			c, suffix, err = parseJSONToolCall(body)
		} else {
			if len(calls) == 0 && len(tools) > 0 {
				types, err = toolParameterTypes(tools)
				if err != nil {
					return nil, text, err
				}
			}
			c, suffix, err = parseQwenToolCall(family, body, types)
		}
		if err != nil {
			rest.WriteString(left[start:])
			return calls, rest.String(), fmt.Errorf("nlp: %s tool call at byte %d: %w", family, len(text)-len(left)+start, err)
		}
		calls = append(calls, c)
		left = suffix
	}
}

// Skip complete reasoning spans without interpreting their tool-call examples.
func nextToolCall(text string, s toolCallSyntax) int {
	start := strings.Index(text, s.open)
	for searched := 0; start >= 0; {
		thought := strings.Index(text[searched:start], s.thinkOpen)
		if thought < 0 {
			return start
		}
		begin := searched + thought + len(s.thinkOpen)
		end := strings.Index(text[begin:], s.thinkClose)
		if end < 0 {
			return -1
		}
		searched = begin + end + len(s.thinkClose)
		if searched > start {
			next := strings.Index(text[searched:], s.open)
			if next < 0 {
				return -1
			}
			start = searched + next
		}
	}
	return -1
}

func toolParameterTypes(tools []json.RawMessage) (map[string]map[string]string, error) {
	type declaration struct {
		Name       string
		Parameters struct {
			Properties map[string]struct{ Type json.RawMessage }
		}
	}
	if len(tools) == 0 {
		return nil, nil
	}
	types := make(map[string]map[string]string, len(tools))
	for i, raw := range tools {
		var d struct {
			declaration
			Function *declaration
		}
		if err := json.Unmarshal(raw, &d); err != nil {
			return nil, fmt.Errorf("nlp: tool %d: %w", i, err)
		}
		spec := d.declaration
		if d.Function != nil {
			spec = *d.Function
		}
		if spec.Name == "" {
			return nil, fmt.Errorf("nlp: tool %d has no function name", i)
		}
		fields := make(map[string]string, len(spec.Parameters.Properties))
		for key, property := range spec.Parameters.Properties {
			// Accept the ordinary scalar type form. A union containing string can
			// use its original text without changing meaning.
			var kind string
			if json.Unmarshal(property.Type, &kind) == nil {
				fields[key] = kind
			} else {
				var union []string
				if json.Unmarshal(property.Type, &union) == nil {
					for _, candidate := range union {
						if candidate == "string" {
							fields[key] = "string"
							break
						}
					}
				}
			}
		}
		types[spec.Name] = fields
	}
	return types, nil
}

// parseJSONToolCall reads one classic Qwen3 call body: a JSON object with a
// name and an arguments object, then the closing tag. Arguments encoded as a
// JSON string holding an object are accepted too.
func parseJSONToolCall(text string) (ChatToolCall, string, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	var call struct {
		Name      *string         `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := dec.Decode(&call); err != nil {
		return ChatToolCall{}, "", err
	}
	if call.Name == nil || *call.Name == "" {
		return ChatToolCall{}, "", fmt.Errorf("call has no function name")
	}
	args := call.Arguments
	if len(args) == 0 || string(args) == "null" {
		args = json.RawMessage("{}")
	}
	if args[0] == '"' {
		var encoded string
		if err := json.Unmarshal(args, &encoded); err != nil {
			return ChatToolCall{}, "", err
		}
		args = json.RawMessage(encoded)
	}
	var compact bytes.Buffer
	if err := json.Compact(&compact, args); err != nil || compact.Bytes()[0] != '{' {
		return ChatToolCall{}, "", fmt.Errorf("arguments of %q are not a JSON object", *call.Name)
	}
	suffix, ok := strings.CutPrefix(trimToolSpace(text[dec.InputOffset():]), qwenToolClose)
	if !ok {
		return ChatToolCall{}, "", fmt.Errorf("expected %s", qwenToolClose)
	}
	return ChatToolCall{Name: *call.Name, Arguments: compact.Bytes()}, suffix, nil
}

func parseQwenToolCall(family, text string, types map[string]map[string]string) (ChatToolCall, string, error) {
	name, left, err := qwenToolTag(text, "<function=")
	if err != nil {
		return ChatToolCall{}, "", err
	}
	args := []byte{'{'}
	keys := make(map[string]struct{})
	for {
		left = trimToolSpace(left)
		if suffix, ok := strings.CutPrefix(left, "</function>"); ok {
			suffix, ok = strings.CutPrefix(trimToolSpace(suffix), qwenToolClose)
			if !ok {
				return ChatToolCall{}, "", fmt.Errorf("expected %s", qwenToolClose)
			}
			return ChatToolCall{Name: name, Arguments: append(args, '}')}, suffix, nil
		}
		key, value, err := qwenToolTag(left, "<parameter=")
		if err != nil {
			return ChatToolCall{}, "", err
		}
		raw, suffix, ok := strings.Cut(value, "</parameter>")
		if !ok {
			return ChatToolCall{}, "", fmt.Errorf("parameter %q missing closing tag", key)
		}
		if _, duplicate := keys[key]; duplicate {
			return ChatToolCall{}, "", fmt.Errorf("duplicate parameter %q", key)
		}
		keys[key] = struct{}{}
		raw = trimToolParameterFrame(raw)
		args = appendToolMember(args, key, qwenArgument(family, raw, types[name][key]))
		left = suffix
	}
}

func qwenToolTag(text, prefix string) (string, string, error) {
	start, ok := strings.CutPrefix(trimToolSpace(text), prefix)
	if !ok {
		return "", "", fmt.Errorf("expected %s…>", prefix)
	}
	name, rest, ok := strings.Cut(start, ">")
	if !ok || !validToolTagName(name, "<>") {
		return "", "", fmt.Errorf("invalid %s name", prefix)
	}
	return name, rest, nil
}

func validToolTagName(name, delimiters string) bool {
	if name == "" || !utf8.ValidString(name) || strings.ContainsAny(name, delimiters) {
		return false
	}
	for _, r := range name {
		if r < 0x20 {
			return false
		}
	}
	return true
}

func trimToolParameterFrame(raw string) string {
	// Remove exactly one boundary line break, including an empty parameter.
	if value, ok := strings.CutPrefix(raw, "\r\n"); ok {
		raw = value
	} else {
		raw = strings.TrimPrefix(raw, "\n")
	}
	if value, ok := strings.CutSuffix(raw, "\r\n"); ok {
		return value
	}
	return strings.TrimSuffix(raw, "\n")
}

func qwenArgument(family, raw, kind string) []byte {
	literal := strings.Trim(raw, " \t\r\n")
	if family == "qwen35" || family == "nemotron-h" {
		switch literal {
		case "True":
			literal = "true"
		case "False":
			literal = "false"
		case "None":
			literal = "null"
		}
	}
	if kind != "string" && (kind != "" || family != "qwen4") &&
		literal != "" && literal[0] != '"' && matchesToolType(kind, literal) {
		var value bytes.Buffer
		if err := json.Compact(&value, []byte(literal)); err == nil {
			return value.Bytes()
		}
	}
	return quoteToolString(raw)
}

func matchesToolType(kind, value string) bool {
	switch kind {
	case "":
		return true
	case "object":
		return value[0] == '{'
	case "array":
		return value[0] == '['
	case "boolean":
		return value == "true" || value == "false"
	case "null":
		return value == "null"
	case "integer", "number":
		numeric := value[0] == '-' || value[0] >= '0' && value[0] <= '9'
		return numeric && (kind == "number" || !strings.ContainsAny(value, ".eE"))
	default:
		return false
	}
}

func quoteToolString(s string) []byte {
	data, _ := json.Marshal(s)
	return data
}

func appendToolMember(args []byte, key string, value []byte) []byte {
	if len(args) > 1 {
		args = append(args, ',')
	}
	args = append(args, quoteToolString(key)...)
	args = append(args, ':')
	return append(args, value...)
}

func trimToolSpace(s string) string { return strings.TrimLeft(s, " \t\r\n") }
