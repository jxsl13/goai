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
