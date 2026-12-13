package gpudecode

// NucleusDraw specifies a pure top-p draw for one row of batched logits.
type NucleusDraw struct {
	// Row is the zero-based index in the logits batch.
	Row int
	// Temperature is the positive softmax temperature.
	Temperature float64
	// TopP is the minimum normalized mass retained by nucleus sampling.
	TopP float64
	// Uniform is the sampler's variate in [0, 1).
	Uniform float64
}

// NucleusResult carries a certified token and its original logit. Token is -1
// when the device cannot certify the draw and the caller must use the reference.
type NucleusResult struct {
	// Token is the selected token ID, or -1 if the draw needs the reference.
	Token int32
	// Logit is the selected token's unscaled logit.
	Logit float32
	// Peak is the largest unscaled logit allowed by the same row mask.
	Peak float32
}
