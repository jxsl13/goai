//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

// GPTAdamWWorkspaceBackend binds temporary training outputs to the
// session allocator on the widened AMX path.
func (cpu *Backend) GPTAdamWWorkspaceBackend(alloc tensor.Allocator) backend.Backend {
	if cpu != std || !bf16amx.Available() {
		return nil
	}
	return &gptAdamWWorkspaceBackend{Backend: cpu, device: tensor.NewCPUDevice(alloc)}
}

// Preserve in-place reuse of private projection results for long contexts.
func (b *gptAdamWWorkspaceBackend) GPTCanReusePrivateBuffers(ctx *backend.Context) bool {
	return ctx != nil && ctx.Backend == b && ctx.Recorder == nil && !ctx.HasOpBackendOverrides()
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
