package nn

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// QLoRAScratch holds one decoded FP32 base for [NewQLoRAWorkspace].
// Share its zero value across layers of the same base shape. Access to
// this buffer is serialized. Do not copy it after first use.
type QLoRAScratch struct {
	mu         sync.Mutex
	base       *tensor.Tensor
	generation uint64
}

// QLoRAWorkspace runs detached FP32 [QLoRALinear] training with a shared
// NF4 decode buffer. Use one workspace per pending forward pass. Do not
// copy it or use it concurrently. Results are borrowed until the next
// Forward. Use QLoRALinear.Forward for recording or gradient hooks.
type QLoRAWorkspace struct {
	q          *QLoRALinear
	scratch    *QLoRAScratch
	inner      *LoRAWorkspace
	generation uint64
}

// NewQLoRAWorkspace binds a CPU or BLAS backend and fixed row count.
// Pass the same scratch to all same-shaped layers to retain only one
// decoded base. A nil scratch allocates a private buffer. Update A and B
// in place between passes and keep the packed base unchanged.
func NewQLoRAWorkspace(be backend.Backend, q *QLoRALinear, rows int, scratch *QLoRAScratch) (*QLoRAWorkspace, error) {
	if q == nil || q.In <= 0 || q.Out <= 0 || q.blockSize <= 0 || q.In > math.MaxInt/q.Out {
		return nil, fmt.Errorf("nn: invalid QLoRA base shape or block size")
	}
	n := q.In * q.Out
	if len(q.packed) != 1+(n-1)/2 || len(q.absmax) != 1+(n-1)/q.blockSize {
		return nil, fmt.Errorf("nn: inconsistent packed QLoRA base")
	}
	if scratch == nil {
		scratch = new(QLoRAScratch)
	}
	scratch.mu.Lock()
	defer scratch.mu.Unlock()
	shape := tensor.Shape{q.In, q.Out}
	base := scratch.base
	if base == nil {
		base = tensor.New(tensor.F32, shape)
	} else if !base.Shape().Equal(shape) {
		return nil, fmt.Errorf("nn: QLoRA scratch has shape %v, want %v", base.Shape(), shape)
	}
	l := &LoRALinear{W: base, A: q.A, B: q.B, R: q.R, Alpha: q.Alpha}
	inner, err := NewLoRAWorkspace(be, l, rows)
	if err != nil {
		return nil, err
	}
	scratch.base = base
	return &QLoRAWorkspace{q: q, scratch: scratch, inner: inner}, nil
}

// decode requires the scratch lock. Only the generation number survives
// on the workspace, so the shared buffer need not retain any layer.
func (w *QLoRAWorkspace) decode() {
	q, s := w.q, w.scratch
	decodeNF4(s.base.Storage().F32(), q.packed, q.absmax, q.blockSize)
	s.generation++
	w.generation = s.generation
}

// Forward decodes the base and computes both projections. Keep x and
// the layer unchanged through Backward. A new call discards the previous pass.
func (w *QLoRAWorkspace) Forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	if err := w.checkLayer(); err != nil {
		return nil, err
	}
	w.scratch.mu.Lock()
	defer w.scratch.mu.Unlock()
	w.decode()
	return w.inner.Forward(x)
}

// Backward consumes the pending pass, returning gradients for A, B and
// optionally x. A nil cotangent seeds ones. Only dX needs the base, which
// is decoded again if another workspace has used the scratch since Forward.
func (w *QLoRAWorkspace) Backward(dy *tensor.Tensor, needInput bool) (da, db, dx *tensor.Tensor, err error) {
	if w.inner == nil || w.inner.x == nil {
		return nil, nil, nil, fmt.Errorf("nn: missing QLoRA forward")
	}
	if needInput {
		w.scratch.mu.Lock()
		defer w.scratch.mu.Unlock()
		if w.generation != w.scratch.generation {
			w.decode()
		}
	}
	return w.inner.Backward(dy, needInput)
}

func (w *QLoRAWorkspace) checkLayer() error {
	if w.inner == nil {
		return fmt.Errorf("nn: uninitialized QLoRA workspace")
	}
	w.inner.x, w.inner.xt = nil, nil
	q, l := w.q, w.inner.layer
	if q.A != l.A || q.B != l.B || q.R != l.R || q.In != l.W.Shape()[0] || q.Out != l.W.Shape()[1] {
		return fmt.Errorf("nn: QLoRA layer changed")
	}
	l.Alpha = q.Alpha
	return nil
}
