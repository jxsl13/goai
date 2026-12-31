package nlp

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"io"
	"slices"
	"strings"
)

// NVIDIA renders properties and extra schema keys in declaration order.
// Keep nested values raw until their field determines the spelling.
type nemotronFields []nemotronField

type nemotronField struct {
	name string
	raw  json.RawMessage
}

// Reuse the token decoder across all objects in one render.
type nemotronSchemaDecoder struct {
	buf bytes.Buffer
	dec jsontext.Decoder
}

func (s *nemotronSchemaDecoder) object(raw json.RawMessage) (nemotronFields, error) {
	s.buf = *bytes.NewBuffer(raw)
	d := &s.dec
	d.Reset(&s.buf)
	if tok, err := d.ReadToken(); err != nil || tok.Kind() != '{' {
		return nil, fmt.Errorf("expected a JSON object")
	}
	fields := make(nemotronFields, 0, 4)
	for {
		key, err := d.ReadToken()
		if err != nil {
			return nil, err
		}
		if key.Kind() == '}' {
			break
		}
		name := key.String()
		if !validToolTagName(name, "<>") {
			return nil, fmt.Errorf("invalid schema key %q", name)
		}
		value, err := d.ReadValue()
		if err != nil {
			return nil, err
		}
		// ReadValue expires on the next read. Retain the corresponding
		// span of the immutable declaration instead of copying each subtree.
		end := int(d.InputOffset())
		fields = append(fields, nemotronField{name, raw[end-len(value) : end]})
	}
	if _, err := d.ReadToken(); err != io.EOF {
		return nil, fmt.Errorf("unexpected data after schema object")
	}
	return fields, nil
}

func (f nemotronFields) get(name string) json.RawMessage {
	for _, field := range f {
		if field.name == name {
			return field.raw
		}
	}
	return nil
}

func writeNemotronSystem(b *strings.Builder, system string, tools []json.RawMessage) error {
	b.WriteString("<|im_start|>system\n")
	if system != "" {
		b.WriteString(system)
		b.WriteString("\n\n")
	}
	b.WriteString("# Tools\n\nYou have access to the following functions:\n\n<tools>")
	var s nemotronSchemaDecoder
	for i, raw := range tools {
		if err := s.writeTool(b, raw); err != nil {
			return fmt.Errorf("nlp: nemotron-h tool %d: %w", i, err)
		}
	}
	b.WriteString(qwen35ToolFooter)
	b.WriteString(chatMLTurnEnd)
	return nil
}

func (s *nemotronSchemaDecoder) writeTool(b *strings.Builder, raw json.RawMessage) error {
	tool, err := s.object(raw)
	if err != nil {
		return err
	}
	if wrapped := tool.get("function"); wrapped != nil {
		tool, err = s.object(wrapped)
		if err != nil {
			return err
		}
	}
	var name string
	if json.Unmarshal(tool.get("name"), &name) != nil || !validToolTagName(name, "<>") {
		return fmt.Errorf("invalid function name")
	}
	b.WriteString("\n<function>\n<name>")
	b.WriteString(name)
	b.WriteString("</name>")
	if err := tool.writeField(b, "description"); err != nil {
		return err
	}
	b.WriteString("\n<parameters>")
	if raw := tool.get("parameters"); raw != nil {
		if err := s.writeParameters(b, raw); err != nil {
			return err
		}
	}
	b.WriteString("\n</parameters>")
	if err := tool.writeExtras(b, "name", "type", "description", "parameters"); err != nil {
		return err
	}
	b.WriteString("\n</function>")
	return nil
}

func (s *nemotronSchemaDecoder) writeParameters(b *strings.Builder, raw json.RawMessage) error {
	params, err := s.object(raw)
	if err != nil {
		return err
	}
	if raw := params.get("properties"); raw != nil {
		props, err := s.object(raw)
		if err != nil {
			return err
		}
		for _, prop := range props {
			fields, err := s.object(prop.raw)
			if err != nil {
				return fmt.Errorf("parameter %q: %w", prop.name, err)
			}
			b.WriteString("\n<parameter>\n<name>")
			b.WriteString(prop.name)
			b.WriteString("</name>")
			for _, key := range []string{"type", "description", "enum"} {
				if err := fields.writeField(b, key); err != nil {
					return err
				}
			}
			if err := fields.writeExtras(b, "name", "type", "description", "enum"); err != nil {
				return err
			}
			b.WriteString("\n</parameter>")
		}
	}
	if err := params.writeExtras(b, "type", "properties", "required"); err != nil {
		return err
	}
	return params.writeField(b, "required")
}

func (f nemotronFields) writeExtras(b *strings.Builder, skip ...string) error {
	for _, field := range f {
		if slices.Contains(skip, field.name) {
			continue
		}
		if !validToolTagName(field.name, "<>/ =\t") {
			return fmt.Errorf("invalid extra field %q", field.name)
		}
		if err := writeNemotronField(b, field.name, field.raw, false); err != nil {
			return err
		}
	}
	return nil
}

func (f nemotronFields) writeField(b *strings.Builder, name string) error {
	if raw := f.get(name); raw != nil {
		return writeNemotronField(b, name, raw, true)
	}
	return nil
}

func writeNemotronField(b *strings.Builder, name string, raw json.RawMessage, standard bool) error {
	b.WriteString("\n<")
	b.WriteString(name)
	b.WriteByte('>')
	switch {
	case standard && name == "type" && raw[0] == '[':
		var kinds []string
		if err := json.Unmarshal(raw, &kinds); err != nil {
			return err
		}
		b.WriteByte('[')
		for i, kind := range kinds {
			if i > 0 {
				b.WriteString(", ")
			}
			if !validToolTagName(kind, "<>'\\") {
				return fmt.Errorf("invalid parameter type %q", kind)
			}
			b.WriteByte('\'')
			b.WriteString(kind)
			b.WriteByte('\'')
		}
		b.WriteByte(']')
	case standard && (name == "enum" || name == "required") || raw[0] == '{' || raw[0] == '[':
		if err := writeQwenJSON(b, raw); err != nil {
			return err
		}
	case raw[0] == '"':
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return err
		}
		if standard && name == "description" {
			s = qwenTrimSpace(s)
		}
		b.WriteString(s)
	case raw[0] == 't':
		b.WriteString("True")
	case raw[0] == 'f':
		b.WriteString("False")
	case raw[0] == 'n':
		b.WriteString("None")
	default:
		if err := writeQwenJSON(b, raw); err != nil {
			return err
		}
	}
	b.WriteString("</")
	b.WriteString(name)
	b.WriteByte('>')
	return nil
}
