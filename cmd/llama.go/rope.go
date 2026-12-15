package main

import "github.com/jxsl13/goai/format/gguf"

// overrideRope replaces the rotary metadata the model loaders read, as
// llama-server replaces the trained values it read from the GGUF.
// llama-server keeps the base as a float, so the override is one too.
func overrideRope(raw *gguf.RawFileHandle, cfg settings) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	if cfg.ropeFreqBase > 0 && arch != "" {
		raw.Metadata[arch+".rope.freq_base"] = float32(cfg.ropeFreqBase)
	}
}
