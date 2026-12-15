package main

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
)

// overrideRope replaces the rotary metadata the model loaders read, as
// llama-server replaces the trained values it read from the GGUF.
// llama-server keeps the base as a float, so the override is one too.
func overrideRope(raw *gguf.RawFileHandle, cfg settings) error {
	arch, _ := raw.Metadata["general.architecture"].(string)
	if cfg.ropeFreqBase > 0 && arch != "" {
		raw.Metadata[arch+".rope.freq_base"] = float32(cfg.ropeFreqBase)
	}
	if cfg.ropeFreqScale == 0 && cfg.ropeScaling == "" {
		return nil
	}
	if !linearRopeArchitectures[arch] {
		return fmt.Errorf("llama.go: --rope-freq-scale, --rope-scale and --rope-scaling are not supported for %s", arch)
	}
	kind := arch + ".rope.scaling.type"
	if cfg.ropeScaling != "" {
		raw.Metadata[kind] = cfg.ropeScaling
	}
	if t, present := raw.Metadata[kind]; present && t != "linear" && t != "none" {
		return fmt.Errorf("llama.go: the model uses %v rotary scaling; pass --rope-scaling linear or none to replace it", t)
	}
	if cfg.ropeFreqScale > 0 {
		raw.Metadata[arch+".rope.scaling.factor"] = float32(1 / cfg.ropeFreqScale)
	}
	return nil
}

// linearRopeArchitectures load through nlp's llama-family configuration,
// which applies rope.scaling.factor for linear scaling.
var linearRopeArchitectures = map[string]bool{"llama": true, "qwen2": true, "qwen3": true, "granite": true, "phi3": true}

// ropeScaleSettings resolves --rope-scale and --rope-freq-scale, which set
// the same value, and checks --rope-scaling.
func (cfg *settings) ropeScaleSettings(scale float64, scaleGiven, freqScaleGiven bool) error {
	if scaleGiven && freqScaleGiven {
		return fmt.Errorf("llama.go: pass either --rope-scale or --rope-freq-scale")
	}
	if scaleGiven {
		if !(scale >= 0) || math.IsInf(scale, 0) {
			return fmt.Errorf("llama.go: --rope-scale must be positive, or 0 for the model's")
		}
		cfg.ropeFreqScale = 0
		if scale > 0 {
			cfg.ropeFreqScale = 1 / scale
		}
	}
	// The GGUF loaders receive the factor 1/scale as float32.
	if factor := float32(1 / cfg.ropeFreqScale); cfg.ropeFreqScale != 0 && !(factor > 0 && factor <= math.MaxFloat32) {
		return fmt.Errorf("llama.go: --rope-freq-scale and --rope-scale must be positive with a float32 factor, or 0 for the model's")
	}
	switch cfg.ropeScaling {
	case "", "none", "linear":
	case "yarn":
		return fmt.Errorf("llama.go: --rope-scaling yarn is not supported; use none or linear")
	default:
		return fmt.Errorf("llama.go: --rope-scaling must be none, linear or yarn")
	}
	return nil
}
