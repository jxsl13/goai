package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
)

// kvOverride is one --override-kv entry: a metadata key and its new value
// as int64, float64, bool or string.
type kvOverride struct {
	key   string
	value any
}

// parseKVOverrides parses llama-server's --override-kv value: comma-separated
// KEY=TYPE:VALUE entries, with type int, float, bool or str. Keys are at
// most 127 bytes and strings at most 127 bytes, as in llama-server. Numbers
// must parse completely; llama-server reads a prefix and ignores the rest.
func parseKVOverrides(value string) ([]kvOverride, error) {
	items := csvRow(value)
	out := make([]kvOverride, 0, len(items))
	var err error
	for _, item := range items {
		key, typed, ok := strings.Cut(item, "=")
		if !ok || key == "" || len(key) >= 128 {
			return nil, fmt.Errorf("malformed KV override %q, want KEY=TYPE:VALUE", item)
		}
		kind, raw, ok := strings.Cut(typed, ":")
		if !ok {
			return nil, fmt.Errorf("malformed KV override %q, want KEY=TYPE:VALUE", item)
		}
		var v any
		switch kind {
		case "int":
			v, err = strconv.ParseInt(raw, 10, 64)
		case "float":
			var number float64
			number, err = strconv.ParseFloat(raw, 64)
			if math.IsNaN(number) || math.IsInf(number, 0) {
				err = fmt.Errorf("expected a finite number")
			}
			v = number
		case "bool":
			if raw != "true" && raw != "false" {
				err = fmt.Errorf("want true or false")
			}
			v = raw == "true"
		case "str":
			if len(raw) > 127 {
				err = fmt.Errorf("value exceeds 127 bytes")
			}
			v = raw
		default:
			return nil, fmt.Errorf("invalid type for KV override %q: use int, float, bool or str", item)
		}
		if err != nil {
			return nil, fmt.Errorf("invalid KV override %q: %w", item, err)
		}
		out = append(out, kvOverride{key, v})
	}
	return out, nil
}

// overrideMetadata applies --override-kv and then the RoPE options, which
// win over an override of the same key as llama-server's context
// parameters win over the model's.
func overrideMetadata(raw *gguf.RawFileHandle, cfg settings) error {
	if err := applyKVOverrides(raw.Metadata, cfg.kvOverrides); err != nil {
		return err
	}
	return overrideRope(raw, cfg)
}

// applyKVOverrides writes the overrides into the GGUF metadata before the
// model loads. A value takes the type of the value it replaces, so every
// metadata reader sees it unchanged; llama-server likewise checks an
// override against the type it reads. New integer keys become uint32 when
// they fit, as GGUF writers store counts, and new floats become float32.
func applyKVOverrides(meta map[string]any, overrides []kvOverride) error {
	for _, o := range overrides {
		v, err := overrideValue(meta[o.key], o.value)
		if err != nil {
			return fmt.Errorf("llama.go: --override-kv %s: %w", o.key, err)
		}
		meta[o.key] = v
	}
	return nil
}

// csvRow splits a value as llama-server's parse_csv_row does: commas
// separate fields, a quote at the start of a field quotes it up to the next
// lone quote, "" inside quotes is a quote, and a quote elsewhere is literal.
func csvRow(input string) []string {
	var fields []string
	var field strings.Builder
	inQuotes := false
	for i := 0; i < len(input); i++ {
		switch ch := input[i]; {
		case ch == '"' && !inQuotes && field.Len() > 0:
			field.WriteByte('"')
		case ch == '"' && !inQuotes:
			inQuotes = true
		case ch == '"' && i+1 < len(input) && input[i+1] == '"':
			field.WriteByte('"')
			i++
		case ch == '"':
			inQuotes = false
		case ch == ',' && !inQuotes:
			fields = append(fields, field.String())
			field.Reset()
		default:
			field.WriteByte(ch)
		}
	}
	return append(fields, field.String())
}

func overrideValue(old, value any) (any, error) {
	switch v := value.(type) {
	case int64:
		fits := func(lo, hi int64) bool { return v >= lo && v <= hi }
		switch old.(type) {
		case nil:
			if fits(0, math.MaxUint32) {
				return uint32(v), nil
			}
			return v, nil
		case uint8:
			return uint8(v), check(fits(0, math.MaxUint8))
		case int8:
			return int8(v), check(fits(math.MinInt8, math.MaxInt8))
		case uint16:
			return uint16(v), check(fits(0, math.MaxUint16))
		case int16:
			return int16(v), check(fits(math.MinInt16, math.MaxInt16))
		case uint32:
			return uint32(v), check(fits(0, math.MaxUint32))
		case int32:
			return int32(v), check(fits(math.MinInt32, math.MaxInt32))
		case uint64:
			return uint64(v), check(v >= 0)
		case int64:
			return v, nil
		}
	case float64:
		switch old.(type) {
		case nil, float32:
			f := float32(v)
			return f, check(!math.IsInf(float64(f), 0))
		case float64:
			return v, nil
		}
	case bool:
		if _, ok := old.(bool); ok || old == nil {
			return v, nil
		}
	case string:
		if _, ok := old.(string); ok || old == nil {
			return v, nil
		}
	}
	return nil, fmt.Errorf("the model stores %T, the override is %T", old, value)
}

func check(ok bool) error {
	if !ok {
		return fmt.Errorf("value out of range for the model's numeric type")
	}
	return nil
}
