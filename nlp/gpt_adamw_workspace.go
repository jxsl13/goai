package nlp

import (
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type gptAdamWWorkspaceProvider interface {
	GPTAdamWWorkspaceBackend(tensor.Allocator) backend.Backend
}

// A workspace belongs to one fixed-shape training session. Once the optimizer
// consumes the gradients, no slice allocated here may survive into another
// step. The session returns its scalar loss in ordinary storage.
type gptAdamWWorkspace struct {
	ctx    *backend.Context
	mu     sync.Mutex
	blocks [][]float32
	block  int
	used   int
	total  int
}

const (
	gptWorkspaceBlock = 4 << 20 // F32 elements per standard block
	gptWorkspaceLimit = 64 << 20
)

func (w *gptAdamWWorkspace) Alloc(dtype tensor.Dtype, n int) any {
	if dtype != tensor.F32 || n <= 0 || n > gptWorkspaceLimit {
		return tensor.Heap().Alloc(dtype, n)
	}

	w.mu.Lock()
	if w.block < len(w.blocks) && len(w.blocks[w.block])-w.used < n {
		w.block++
		w.used = 0
	}
	for w.block < len(w.blocks) && len(w.blocks[w.block]) < n {
		w.block++
	}
	if w.block == len(w.blocks) {
		size := max(n, gptWorkspaceBlock)
		if size > gptWorkspaceLimit-w.total {
			w.mu.Unlock()
			return tensor.Heap().Alloc(dtype, n)
		}
		w.blocks = append(w.blocks, make([]float32, size))
		w.total += size
	}
	end := w.used + n
	values := w.blocks[w.block][w.used:end:end]
	w.used = end
	w.mu.Unlock()
	clear(values)
	return values
}

// Free leaves the backing storage in the workspace until the step ends.
func (*gptAdamWWorkspace) Free(any) {}

func (*gptAdamWWorkspace) Alignment() int { return 0 }

// reset runs after the session's synchronous work and while its mutex is held.
func (w *gptAdamWWorkspace) reset() {
	w.block = 0
	w.used = 0
}
