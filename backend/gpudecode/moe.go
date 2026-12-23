package gpudecode

import "time"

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
// their weighted SwiGLU outputs to the residual. Raw routing normalizes
// against the full router distribution. With a selection bias, the bias
// applies after gating for ranking, and only the unbiased probabilities
// enter the selected weights. Sigmoid gating requires a selection bias.
type MoERecorder interface {
	MoEAdd(x, logits, residual, selectionBias Buffer, experts Weight, rows, topK int, raw, sigmoid bool, scale float32) error
}

// ExpertStream keeps part of the experts of a checkpoint in device memory and
// reads the others when a token selects them. The weights that it returns take
// the place of a complete bank in [MoERecorder]. Recording them waits for the
// commands recorded so far, because the host must see which experts are needed.
// A stream must not be used by several recorders at once.
type ExpertStream interface {
	// MapExperts returns the experts of one layer. The names give the gate, up
	// and down tensors.
	MapExperts(names [3]string) (Weight, error)
	// Stats returns totals over all layers. It is safe for concurrent use.
	Stats() ExpertStreamStats
	// Close releases the shared buffers and files, but not the weights.
	Close() error
}

// ExpertStreamStats counts the work of an [ExpertStream].
type ExpertStreamStats struct {
	// Hits counts selected experts that were in memory, once per batch and layer.
	Hits uint64
	// Misses counts selected experts that were read.
	Misses uint64
	// BytesRead is the size of the experts that were read.
	BytesRead uint64
	// ReadWait is the time during which the device had to wait for reads.
	ReadWait time.Duration
}
