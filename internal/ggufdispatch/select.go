// Package ggufdispatch resolves model families shared by inference backends.
package ggufdispatch

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
)

// Family resolves the decoder family of an open checkpoint. Mixtral
// uses the llama tag with routed expert tensors instead of a dense FFN.
func Family(raw *gguf.RawFileHandle) string {
	arch, _ := raw.Metadata["general.architecture"].(string)
	if arch == "llama" {
		if _, routed := raw.Tensors["blk.0.ffn_gate_exps.weight"]; routed {
			return "mixtral"
		}
	}
	return arch
}

// Select chooses a decoder for a raw GGUF and lists the registered families on failure.
func Select[T any](raw *gguf.RawFileHandle, target string, loaders map[string]T) (T, error) {
	var zero T
	if raw == nil || raw.RawFile == nil {
		return zero, fmt.Errorf("%s: missing raw GGUF", target)
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	family := Family(raw)
	if loader, ok := loaders[family]; ok {
		return loader, nil
	}
	supported := strings.Join(slices.Sorted(maps.Keys(loaders)), ", ")
	if family != arch {
		return zero, fmt.Errorf("%s: unsupported GGUF architecture %q (%s); supported models: %s", target, arch, family, supported)
	}
	return zero, fmt.Errorf("%s: unsupported GGUF architecture %q; supported models: %s", target, arch, supported)
}
