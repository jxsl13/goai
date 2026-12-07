//go:build cgo && goexperiment.simd

package cpu

import (
	"runtime"
	"syscall"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu/internal/accel"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	if m2CheckpointAMXPhysical {
		mhaBandAccelerate = accel.MHABandSGEMM
		mhaBandAccelerateView = accel.MHABandSGEMMView
	}
}

// GPTAttentionScope retains attention probabilities only for one private
// GPT training evaluation on the tuned Accelerate path. The returned cleanup
// releases any saved bands that backward did not consume.
func (b *Backend) GPTAttentionScope(ctx *backend.Context, seq, maxBytes int) (backend.Backend, func()) {
	if b != std || ctx == nil || ctx.Backend != b || mhaBandAccelerateView == nil ||
		seq < 1024 || seq > 4096 || seq%128 != 0 || maxBytes < 4 {
		return nil, nil
	}
	scope := &gptAttentionBackend{Backend: b, limit: maxBytes / 4, mapRows: mapGPTAttentionRows}
	return scope, scope.close
}

// Large probability matrices are private to a forward/backward pair. Map
// them outside the Go heap so each mapping can be returned as soon as the
// gradient has consumed it. Small scopes reuse the existing heap pool.
func mapGPTAttentionRows(count int) (*[]float32, func()) {
	// Smaller buffers benefited from the hot heap pool in matched runs.
	const minMappedElements = (256 << 20) / 4
	if count < minMappedElements {
		return nil, nil
	}
	mapped, err := syscall.Mmap(-1, 0, count*4, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		return nil, nil
	}
	data := unsafe.Slice((*float32)(unsafe.Pointer(&mapped[0])), count)
	cleanup := runtime.AddCleanup(&data, unmapGPTAttentionRows, mapped)
	return &data, func() {
		cleanup.Stop()
		unmapGPTAttentionRows(mapped)
		runtime.KeepAlive(&data)
	}
}

func unmapGPTAttentionRows(mapped []byte) { _ = syscall.Munmap(mapped) }

func (b *gptAttentionBackend) CanParallelMatMulGrad(ctx *backend.Context, a, w, grad *tensor.Tensor) bool {
	return b.Backend.CanParallelMatMulGrad(ctx.WithBackend(b.Backend), a, w, grad)
}
