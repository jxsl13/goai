package nlp

import (
	"sync"

	"github.com/jxsl13/goai/tensor"
)

// f32Workspace owns temporary tensors for one synchronous phase. A
// reset invalidates all its allocations, including any tensor views.
type f32Workspace struct {
	blockSize int
	mu        sync.Mutex
	blocks    [][]float32
	block     int
	used      int
	total     int
}

const (
	defaultWorkspaceBlock = 4 << 20 // F32 elements per standard block
	f32WorkspaceLimit     = 64 << 20
)

func (w *f32Workspace) Alloc(dtype tensor.Dtype, n int) any {
	if dtype != tensor.F32 || n <= 0 || n > f32WorkspaceLimit {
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
		size := w.blockSize
		if size == 0 {
			size = defaultWorkspaceBlock
		}
		size = max(n, size)
		if size > f32WorkspaceLimit-w.total {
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
func (*f32Workspace) Free(any) {}

func (*f32Workspace) Alignment() int { return 0 }

// reset requires exclusive ownership after all synchronous users return.
func (w *f32Workspace) reset() {
	w.block = 0
	w.used = 0
}
