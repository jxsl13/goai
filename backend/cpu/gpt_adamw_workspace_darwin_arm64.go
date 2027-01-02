package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type gptAdamWWorkspaceBackend struct {
	*Backend
	device tensor.Device
}

func (b *gptAdamWWorkspaceBackend) Device() tensor.Device { return b.device }

func (b *gptAdamWWorkspaceBackend) CanParallelMatMulGrad(ctx *backend.Context, a, w, grad *tensor.Tensor) bool {
	return b.Backend.CanParallelMatMulGrad(ctx.WithBackend(b.Backend), a, w, grad)
}

func (b *gptAdamWWorkspaceBackend) GPTCrossEntropyGradIntoLogits(ctx *backend.Context, logits, targets *tensor.Tensor) *tensor.Tensor {
	if ctx == nil || ctx.Backend != b || ctx.Recorder != nil || ctx.HasOpBackendOverrides() {
		return nil
	}
	return gptCrossEntropyGradIntoLogits(ctx, logits, targets)
}

// Kernel keeps the reference embedding scatter on the session's CPU
// device. Ordinary backend fallback would allocate a fresh vocabulary-sized
// gradient on the heap for every step.
func (b *gptAdamWWorkspaceBackend) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	k, ok := b.Backend.Kernel(op, dt)
	if !ok && dt == tensor.F32 && op == backend.OpEmbedBackward {
		if ref := backend.Reference(); ref != nil {
			return ref.Kernel(op, dt)
		}
	}
	return k, ok
}

// ExactF32MeanLoss reports whether removing an unused ignore index
// preserves the FP32 cross-entropy arithmetic on this workspace.
func (*gptAdamWWorkspaceBackend) ExactF32MeanLoss() bool { return !vexpF32Fast }
