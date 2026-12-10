//go:build cgo && goexperiment.simd

package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// CanParallelMatMulGrad reports whether the native backend can run the
// two independent matmul gradients concurrently.
func (cpu *Backend) CanParallelMatMulGrad(ctx *backend.Context, a, b, cotangent *tensor.Tensor) bool {
	if a != nil && a.Dtype() == tensor.F64 {
		return cpu.canParallelMatMulGradM2(ctx, a, b, cotangent, tensor.F64)
	}
	// Each independent product can use four Accelerate threads while the
	// Go runtime schedules both over the eight performance cores.
	if !physicalM2Pro || m2ProjectionWorkers < 4 || gemmF32Accel == nil || runtime.GOMAXPROCS(0) < 8 ||
		cpu != std || ctx == nil || ctx.Backend != cpu || ctx.Recorder != nil ||
		a == nil || b == nil || cotangent == nil ||
		a.Dtype() != tensor.F32 || b.Dtype() != tensor.F32 || cotangent.Dtype() != tensor.F32 ||
		a.Ndim() != 2 || b.Ndim() != 2 || cotangent.Ndim() != 2 {
		return false
	}
	m, k, n := a.Shape()[0], a.Shape()[1], b.Shape()[1]
	if min(m, k, n) < 128 || max(m, k, n) > 4096 ||
		b.Shape()[0] != k || cotangent.Shape()[0] != m || cotangent.Shape()[1] != n {
		return false
	}
	work := int64(m) * int64(k) * int64(n)
	if work >= 1<<25 && work <= 1<<29 {
		return true
	}
	// The longer GPT feed-forward and output GEMMs also benefit from
	// concurrent products at 1,024 tokens. At 1,536 and 2,048 tokens
	// the additional concurrency had no consistent training gain.
	return work > 1<<29 && work <= 1<<31 && m == 1024 &&
		min(k, n) == 512 && max(k, n)%128 == 0
}

// GPTAdamWWorkspaceBackend binds temporary training outputs to the supplied
// allocator on the physical M2 Pro. Buffer reuse is independent of the
// worker budget used by the projection kernels.
func (cpu *Backend) GPTAdamWWorkspaceBackend(alloc tensor.Allocator) backend.Backend {
	if cpu != std || !physicalM2Pro || gemmF32Accel == nil {
		return nil
	}
	return &gptAdamWWorkspaceBackend{Backend: cpu, device: tensor.NewCPUDevice(alloc)}
}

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
