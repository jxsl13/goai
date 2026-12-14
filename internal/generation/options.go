// Package generation shares generation controls across CPU and GPU decoders.
package generation

import "github.com/jxsl13/goai/backend"

// Config holds the options applied to one generation call.
type Config struct {
	Backend            backend.Backend // explicit backend for decoders that can choose one
	EOS                []int           // caller-provided stop ids
	StopOnEOS          bool            // explicit and sampler-provided stop ids are active
	TokenCallback      func(int) bool  // observes an emitted token and can end generation
	MTP                bool            // enables checkpoint-trained speculative decoding
	PromptLookup       bool            // enables adaptive Qwen3.5 Metal speculation
	DisableSpeculation bool            // disables speculative execution for this request
}

// Resolve applies functional options in order.
func Resolve[O ~func(*Config)](opts []O) Config {
	var c Config
	for _, opt := range opts {
		opt(&c)
	}
	return c
}

// Stop observes an emitted token and reports whether it ends the sequence.
// The observer sees the stop token as well as every preceding token.
func (c *Config) Stop(token int, sampler any) bool {
	if c.TokenCallback != nil && c.TokenCallback(token) {
		return true
	}
	if !c.StopOnEOS {
		return false
	}
	for _, id := range c.EOS {
		if token == id {
			return true
		}
	}
	if stopper, ok := sampler.(interface{ StopTokens() []int }); ok {
		for _, id := range stopper.StopTokens() {
			if token == id {
				return true
			}
		}
	}
	return false
}

// Emit appends up to limit verified tokens and stops at the first token
// that satisfies the controls.
func (c *Config) Emit(out, tokens []int, limit int, sampler any) ([]int, bool) {
	for _, token := range tokens[:min(limit, len(tokens))] {
		out = append(out, token)
		if c.Stop(token, sampler) {
			return out, true
		}
	}
	return out, false
}
