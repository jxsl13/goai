package nlp

import (
	"sync"

	"github.com/jxsl13/goai/tensor"
)

type f32Workspace = trainingWorkspace[float32]

// trainingWorkspace owns temporary tensors for one synchronous phase. A
// reset invalidates all its allocations, including any tensor views.
type trainingWorkspace[T float32 | float64 | uint16] struct {
	blockSize int
	mu        sync.Mutex
	blocks    [][]T
	block     int
	used      int
	total     int
	// Optional boxed views for repeated allocation sequences. Access
	// is serialized with block selection. Variable shapes can change
	// both the start address and length of a slot.
	views []any
	next  int
}

const (
	defaultWorkspaceBlock = 4 << 20 // F32 elements per standard block
	f32WorkspaceLimit     = 64 << 20
)

// Alloc returns zeroed storage valid until reset. Other element types
// and requests beyond the workspace limit use ordinary heap storage.
func (w *trainingWorkspace[T]) Alloc(dtype tensor.Dtype, n int) any {
	var zero T
	match := false
	limit := f32WorkspaceLimit
	switch any(zero).(type) {
	case float32:
		match = dtype == tensor.F32
	case float64:
		match = dtype == tensor.F64
		limit /= 2
	case uint16:
		match = dtype.IsFloat16()
		limit *= 2
	}
	if !match || n <= 0 || n > limit {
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
		if size > limit-w.total {
			w.mu.Unlock()
			return tensor.Heap().Alloc(dtype, n)
		}
		w.blocks = append(w.blocks, make([]T, size))
		w.total += size
	}
	end := w.used + n
	values := w.blocks[w.block][w.used:end:end]
	w.used = end
	if w.next < len(w.views) {
		i := w.next
		w.next++
		cached := w.views[i]
		if old, ok := cached.([]T); !ok || len(old) != n || &old[0] != &values[0] {
			cached = values
			w.views[i] = cached
		}
		w.mu.Unlock()
		clear(values)
		return cached
	}
	w.mu.Unlock()
	clear(values)
	return values
}

// Free leaves the backing storage in the workspace until the step ends.
func (*trainingWorkspace[T]) Free(any) {}

// Alignment requests only the natural alignment of the element type.
func (*trainingWorkspace[T]) Alignment() int { return 0 }

// reset requires exclusive ownership after all synchronous users return.
func (w *trainingWorkspace[T]) reset() {
	w.next = 0
	w.block = 0
	w.used = 0
}
