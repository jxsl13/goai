package gpudecode

// MaskedSampleDraw specifies a filtered draw for one row of batched logits.
type MaskedSampleDraw struct {
	// Row is the zero-based index in the logits batch.
	Row int
	// Temperature is the softmax temperature. Zero selects greedy decoding.
	Temperature float64
	// TopP is the minimum normalized mass retained by nucleus sampling.
	// Zero or one leaves the distribution unchanged.
	TopP float64
	// TopK limits sampling to the k highest logits and any ties at the cutoff.
	// Zero leaves the distribution unchanged.
	TopK int
	// MinP is the minimum probability relative to the most probable token.
	// Zero leaves the distribution unchanged.
	MinP float64
	// TemperatureLast applies TopK, TopP and MinP to the unscaled
	// distribution and the temperature only to the survivors, as llama.cpp's
	// default sampler chain does.
	TemperatureLast bool
	// Uniform is the sampler's variate in [0, 1).
	Uniform float64
	// Patches replaces selected logits for this draw, sorted by unique ID.
	Patches []LogitPatch
}

// LogitPatch is one adjusted score used during sampling.
type LogitPatch struct {
	// ID is the vocabulary index in the draw's row.
	ID int
	// Score is the replacement logit before temperature scaling.
	Score float64
}

// MaskedSampleResult carries a certified token and its original logit. Token is -1
// when the device cannot certify the draw and the caller must use the reference.
type MaskedSampleResult struct {
	// Token is the selected token ID, or -1 if the draw needs the reference.
	Token int32
	// Logit is the selected token's unscaled logit.
	Logit float32
	// Peak is the largest unscaled logit allowed by the same row mask.
	Peak float32
}
