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
	kindKey := arch + ".rope.scaling.type"
	kind, present := raw.Metadata[kindKey]
	if cfg.ropeScaling != "" {
		kind, present = cfg.ropeScaling, true
	}
	yarn := present && kind == "yarn"
	if err := cfg.yarn.check(yarn); err != nil {
		return err
	}
	if cfg.ropeFreqScale == 0 && cfg.ropeScaling == "" && !(yarn && cfg.yarn.changesModel()) {
		return nil
	}
	if !linearRopeArchitectures[arch] || yarn && !yarnRopeArchitectures[arch] {
		return fmt.Errorf("llama.go: rotary scaling options are not supported for %s", arch)
	}
	if present && kind != "linear" && kind != "none" && kind != "yarn" {
		return fmt.Errorf("llama.go: the model uses %v rotary scaling; pass --rope-scaling linear, yarn or none to replace it", kind)
	}
	if cfg.ropeScaling != "" {
		raw.Metadata[kindKey] = cfg.ropeScaling
	}
	if cfg.ropeFreqScale > 0 {
		raw.Metadata[arch+".rope.scaling.factor"] = float32(1 / cfg.ropeFreqScale)
	}
	if yarn {
		cfg.yarn.apply(raw.Metadata, arch+".rope.scaling.")
	}
	return nil
}

// linearRopeArchitectures load through nlp's llama-family configuration,
// which applies rope.scaling.factor for linear scaling.
var linearRopeArchitectures = map[string]bool{"llama": true, "qwen2": true, "qwen3": true, "granite": true, "phi3": true}

// yarnRopeArchitectures are the llama-family architectures whose loaders
// apply YaRN scaling.
var yarnRopeArchitectures = map[string]bool{"llama": true, "qwen2": true, "qwen3": true, "granite": true}

// yarnSettings holds llama-server's --yarn-* options. Negative floats and a
// zero context mean the model's value, as in llama-server.
type yarnSettings struct {
	origCtx                                   int
	extFactor, attnFactor, betaSlow, betaFast float64
}

func (y yarnSettings) validate() error {
	if y.origCtx < 0 || uint64(y.origCtx) > math.MaxUint32 {
		return fmt.Errorf("llama.go: --yarn-orig-ctx must be between 0 and %d", uint32(math.MaxUint32))
	}
	for _, f := range []struct {
		name  string
		value float64
	}{{"ext-factor", y.extFactor}, {"attn-factor", y.attnFactor}, {"beta-slow", y.betaSlow}, {"beta-fast", y.betaFast}} {
		if math.IsNaN(f.value) || math.IsInf(f.value, 0) || f.value > math.MaxFloat32 {
			return fmt.Errorf("llama.go: --yarn-%s must be a finite float32", f.name)
		}
	}
	return nil
}

// check refuses the --yarn-* values llama.go cannot apply. llama-server
// mixes interpolation and extrapolation by --yarn-ext-factor; llama.go
// implements the full mix of 1 that YaRN uses and none (0) otherwise.
// --yarn-attn-factor only scales rotations without YaRN, where llama.go
// supports its default of 1; under YaRN llama-server ignores it.
func (y yarnSettings) check(yarn bool) error {
	switch {
	case y.extFactor < 0:
	case yarn && y.extFactor != 1:
		return fmt.Errorf("llama.go: --yarn-ext-factor must be 1 with YaRN scaling")
	case !yarn && y.extFactor != 0:
		return fmt.Errorf("llama.go: --yarn-ext-factor other than 0 needs YaRN scaling (--rope-scaling yarn)")
	}
	if !yarn && y.attnFactor >= 0 && y.attnFactor != 1 {
		return fmt.Errorf("llama.go: --yarn-attn-factor other than 1 needs YaRN scaling, where it has no effect")
	}
	// A single override must be checked against the other bound from the
	// checkpoint. The GGUF loader validates that pair after applying overrides.
	if yarn && (y.betaSlow == 0 || y.betaFast == 0 || (y.betaSlow > 0 && y.betaFast > 0 && y.betaFast <= y.betaSlow)) {
		return fmt.Errorf("llama.go: --yarn-beta-fast must be greater than --yarn-beta-slow, which must be positive")
	}
	return nil
}

// changesModel reports whether the options replace any YaRN metadata.
func (y yarnSettings) changesModel() bool {
	return y.origCtx > 0 || y.extFactor >= 0 || y.betaSlow >= 0 || y.betaFast >= 0
}

// apply writes the given YaRN options over the model's metadata.
func (y yarnSettings) apply(meta map[string]any, prefix string) {
	if y.origCtx > 0 {
		meta[prefix+"original_context_length"] = uint32(y.origCtx)
	}
	if y.betaSlow >= 0 {
		meta[prefix+"yarn_beta_slow"] = float32(y.betaSlow)
	}
	if y.betaFast >= 0 {
		meta[prefix+"yarn_beta_fast"] = float32(y.betaFast)
	}
	if y.extFactor >= 0 {
		meta[prefix+"yarn_ext_factor"] = float32(y.extFactor)
	}
}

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
	case "", "none", "linear", "yarn":
	default:
		return fmt.Errorf("llama.go: --rope-scaling must be none, linear or yarn")
	}
	return nil
}
