package serve

import (
	"encoding/json"
	"fmt"
)

func schemaGrammarInput(raw json.RawMessage) error {
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return err
	}
	if root["type"] != "object" {
		return fmt.Errorf("json_schema root must have type object")
	}
	return checkSchema(root)
}

// Keep constraints that the grammar converter would otherwise ignore out of
// the wire API, where callers expect advertised constraints to be enforced.
func checkSchema(node any) error {
	obj, ok := node.(map[string]any)
	if !ok {
		return fmt.Errorf("json_schema entries must be objects")
	}
	for key, value := range obj {
		switch key {
		case "type", "description", "title", "enum", "const":
		case "items":
			if err := checkSchema(value); err != nil {
				return err
			}
		case "properties":
			props, ok := value.(map[string]any)
			if !ok {
				return fmt.Errorf("json_schema properties must be an object")
			}
			for _, child := range props {
				if err := checkSchema(child); err != nil {
					return err
				}
			}
		case "required":
			required, ok := value.([]any)
			if !ok {
				return fmt.Errorf("json_schema required must be a list of property names")
			}
			props, _ := obj["properties"].(map[string]any)
			for _, item := range required {
				name, ok := item.(string)
				if _, exists := props[name]; !ok || !exists {
					return fmt.Errorf("json_schema required entry is not a declared property")
				}
			}
		case "additionalProperties":
			if value != false {
				return fmt.Errorf("json_schema additionalProperties supports only false")
			}
		case "anyOf":
			alternates, ok := value.([]any)
			if !ok || len(alternates) == 0 {
				return fmt.Errorf("json_schema anyOf must be a nonempty array")
			}
			for _, child := range alternates {
				if err := checkSchema(child); err != nil {
					return err
				}
			}
		default:
			return fmt.Errorf("unsupported json_schema keyword %q", key)
		}
	}
	return nil
}
