//go:build cuda && cgo && (linux || windows)

package llamagpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/cuda"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// BatchedSeq is the legacy name for [gpu.BatchedSeq].
type BatchedSeq = gpu.BatchedSeq

// BatchedDecoderF16 preserves the CUDA-specific logits result of the legacy decoder.
type BatchedDecoderF16 struct{ decoder *gpu.BatchedDecoderF16 }

// NewBatchedDecoderF16 creates a CUDA-backed F16 batch decoder.
func NewBatchedDecoderF16(m *nlp.Llama, maxSeqs, maxLen int) (*BatchedDecoderF16, error) {
	decoder, err := gpu.NewBatchedDecoderF16(m, maxSeqs, maxLen)
	if err != nil {
		return nil, err
	}
	return &BatchedDecoderF16{decoder}, nil
}

// NewSequence creates an empty sequence.
func (d *BatchedDecoderF16) NewSequence() *BatchedSeq { return d.decoder.NewSequence() }

// Logits returns a caller-owned CUDA buffer with one vocabulary row per sequence.
func (d *BatchedDecoderF16) Logits(active []*BatchedSeq, toks []int32) (*cuda.DeviceF32, error) {
	out, err := d.decoder.Logits(active, toks)
	if err != nil {
		return nil, err
	}
	logits, ok := out.(*cuda.DeviceF32)
	if !ok {
		out.Free()
		return nil, fmt.Errorf("llamagpu: expected CUDA device logits, got %T", out)
	}
	return logits, nil
}

// Decode performs one batched decode step with device-side greedy sampling.
func (d *BatchedDecoderF16) Decode(active []*BatchedSeq, toks []int32) ([]int32, error) {
	return d.decoder.Decode(active, toks)
}

// Close frees the resident weights and KV pools.
func (d *BatchedDecoderF16) Close() {
	if d != nil && d.decoder != nil {
		d.decoder.Close()
	}
}
