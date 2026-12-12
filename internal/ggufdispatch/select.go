// Package ggufdispatch resolves model families shared by inference backends.
package ggufdispatch

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
)

// Select chooses a decoder for a raw GGUF and lists the registered families on failure.
func Select[T any](raw *gguf.RawFileHandle, target string, loaders map[string]T) (T, error) {
	var zero T
	if raw == nil || raw.RawFile == nil {
		return zero, fmt.Errorf("%s: missing raw GGUF", target)
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	family := arch
	if arch == "llama" {
		// llama.cpp uses the llama architecture tag for Mixtral. A routed
		// expert projection distinguishes it from a dense Llama checkpoint.
		if _, routed := raw.Tensors["blk.0.ffn_gate_exps.weight"]; routed {
			family = "mixtral"
		}
	}
	if loader, ok := loaders[family]; ok {
		return loader, nil
	}
	supported := strings.Join(slices.Sorted(maps.Keys(loaders)), ", ")
	if family != arch {
		return zero, fmt.Errorf("%s: unsupported GGUF architecture %q (%s); supported models: %s", target, arch, family, supported)
	}
	return zero, fmt.Errorf("%s: unsupported GGUF architecture %q; supported models: %s", target, arch, supported)
}
