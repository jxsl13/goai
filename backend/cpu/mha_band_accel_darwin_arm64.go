//go:build cgo && goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu/internal/accel"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	if m2CheckpointAMXPhysical {
		mhaBandAccelerate = accel.MHABandSGEMM
		mhaBandAccelerateView = accel.MHABandSGEMMView
		mhaBandScore = accel.MHABandScore
	}
}

// GPTAttentionScope retains attention probabilities only for one private
// GPT training evaluation on the tuned Accelerate path. The returned cleanup
// releases any saved bands that backward did not consume. Released mappings
// can be reused by later evaluations for up to one second.
func (b *Backend) GPTAttentionScope(ctx *backend.Context, seq, maxBytes int) (backend.Backend, func()) {
	if b != std || ctx == nil || ctx.Backend != b || mhaBandAccelerateView == nil ||
		seq < 1024 || seq > 4096 || seq%128 != 0 || maxBytes < 4 {
		return nil, nil
	}
	scope := &gptAttentionBackend{Backend: b, limit: maxBytes / 4, mapRows: mapGPTAttentionRows}
	return scope, scope.close
}

func (b *gptAttentionBackend) CanParallelMatMulGrad(ctx *backend.Context, a, w, grad *tensor.Tensor) bool {
	return b.Backend.CanParallelMatMulGrad(ctx.WithBackend(b.Backend), a, w, grad)
}
