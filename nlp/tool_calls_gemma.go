package nlp

import (
	"encoding/json"
	"fmt"
	"strings"
)

func parseGemmaToolCall(body string) (ChatToolCall, string, error) {
	body, ok := strings.CutPrefix(trimToolSpace(body), "call:")
	if !ok {
		return ChatToolCall{}, "", fmt.Errorf("expected call:")
	}
	name, rest, ok := strings.Cut(body, "{")
	if !ok || !validToolTagName(name, "<>}:,[] \t") {
		return ChatToolCall{}, "", fmt.Errorf("invalid function name")
	}
	p := gemmaToolParser{text: rest}
	args, err := p.object(0)
	if err != nil {
		return ChatToolCall{}, "", err
	}
	suffix, ok := strings.CutPrefix(trimToolSpace(p.text), gemmaToolClose)
	if !ok {
		return ChatToolCall{}, "", fmt.Errorf("expected %s", gemmaToolClose)
	}
	return ChatToolCall{Name: name, Arguments: args}, suffix, nil
}

type gemmaToolParser struct{ text string }

func (p *gemmaToolParser) take(literal string) bool {
	rest, ok := strings.CutPrefix(trimToolSpace(p.text), literal)
	if ok {
		p.text = rest
	}
	return ok
}

func (p *gemmaToolParser) quoted() (string, error) {
	value, suffix, ok := strings.Cut(p.text, gemmaToolQuote)
	if !ok {
		return "", fmt.Errorf("unterminated Gemma string")
	}
	p.text = suffix
	return value, nil
}

func (p *gemmaToolParser) key() (string, error) {
	if p.take(gemmaToolQuote) {
		return p.quoted()
	}
	text := trimToolSpace(p.text)
	end := strings.IndexByte(text, ':')
	if end < 0 {
		return "", fmt.Errorf("invalid Gemma object key")
	}
	name := strings.TrimRight(text[:end], " \t\r\n")
	if !validToolTagName(name, "<>{},:[]") {
		return "", fmt.Errorf("invalid Gemma object key")
	}
	p.text = text[end:]
	return name, nil
}

func (p *gemmaToolParser) object(depth int) ([]byte, error) {
	args := []byte{'{'}
	if p.take("}") {
		return append(args, '}'), nil
	}
	keys := make(map[string]struct{})
	for {
		key, err := p.key()
		if err != nil {
			return nil, err
		}
		if !p.take(":") {
			return nil, fmt.Errorf("expected colon after Gemma object key")
		}
		if _, duplicate := keys[key]; duplicate {
			return nil, fmt.Errorf("duplicate Gemma key %q", key)
		}
		keys[key] = struct{}{}
		value, err := p.value(depth + 1)
		if err != nil {
			return nil, err
		}
		args = appendToolMember(args, key, value)
		if p.take("}") {
			return append(args, '}'), nil
		}
		if !p.take(",") {
			return nil, fmt.Errorf("expected comma or closing brace in Gemma object")
		}
	}
}

func (p *gemmaToolParser) value(depth int) ([]byte, error) {
	const maxDepth = 128
	if depth > maxDepth {
		return nil, fmt.Errorf("Gemma tool argument nesting exceeds %d levels", maxDepth)
	}
	switch {
	case p.take(gemmaToolQuote):
		value, err := p.quoted()
		if err != nil {
			return nil, err
		}
		return quoteToolString(value), nil
	case p.take("{"):
		return p.object(depth)
	case p.take("["):
		out := []byte{'['}
		if p.take("]") {
			return append(out, ']'), nil
		}
		for {
			value, err := p.value(depth + 1)
			if err != nil {
				return nil, err
			}
			out = append(out, value...)
			if p.take("]") {
				return append(out, ']'), nil
			}
			if !p.take(",") {
				return nil, fmt.Errorf("expected comma or closing bracket in Gemma array")
			}
			out = append(out, ',')
		}
	default:
		p.text = trimToolSpace(p.text)
		end := strings.IndexAny(p.text, " ,]}\t\r\n")
		if end < 0 {
			end = len(p.text)
		}
		literal := p.text[:end]
		if literal == "" || strings.ContainsAny(literal[:1], "\"{[") || !json.Valid([]byte(literal)) {
			return nil, fmt.Errorf("invalid Gemma primitive")
		}
		p.text = p.text[end:]
		return []byte(literal), nil
	}
}
