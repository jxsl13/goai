package gpudecode

// MoEExpert holds three GGUF-encoded SwiGLU projection matrices in row order.
type MoEExpert struct {
	// Gate stores the [hidden, width] gate matrix.
	Gate []byte
	// Up stores the [hidden, width] up matrix in the same quantized format as Gate.
	Up []byte
	// Down stores the [width, hidden] down matrix.
	Down []byte
}

// MoEFactory uploads expert banks for indexed execution.
type MoEFactory interface {
	UploadDecodeMoEExperts(experts []MoEExpert, width, hidden int, gateType, downType uint32) (Weight, error)
}

// MoERecorder selects the live experts from resident router logits and adds
// their weighted SwiGLU outputs to the residual. Raw selection normalizes
// against the full router distribution before applying scale.
type MoERecorder interface {
	MoEAdd(x, logits, residual Buffer, experts Weight, rows, topK int, raw bool, scale float32) error
}
