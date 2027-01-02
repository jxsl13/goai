package nn

import (
	"fmt"

	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// LoRABatch stores a snapshot of a fixed FP32 input and its frozen base
// projection. Reuse it only with the workspace that prepared it. Prepare
// again if the input or base changes. The adapter can change in place.
type LoRABatch struct {
	owner             *LoRAWorkspace
	x, xt, projection *tensor.Tensor
}

// Prepare snapshots x and computes x·W once for repeated adapter updates.
// It discards any pending forward pass. Keep W frozen and independent of
// both adapter weights while the batch is in use.
func (w *LoRAWorkspace) Prepare(x *tensor.Tensor) (*LoRABatch, error) {
	if err := w.checkInput(x); err != nil {
		return nil, err
	}
	base := w.base.Storage().F32()
	if strided.OverlapF32(base, w.a.Storage().F32()) || strided.OverlapF32(base, w.b.Storage().F32()) {
		return nil, fmt.Errorf("nn: frozen LoRA base overlaps adapter weights")
	}
	b := &LoRABatch{owner: w, x: x.Cast(tensor.F32), projection: tensor.New(tensor.F32, w.y.Shape())}
	b.xt, _ = b.x.Transpose(0, 1)
	if err := w.product(b.projection, b.x, w.base); err != nil {
		return nil, err
	}
	return b, nil
}

// ForwardPrepared combines the saved projection with fresh adapter
// products. Use [LoRAWorkspace.Backward] as for a regular forward pass.
// The returned tensor is borrowed until the next forward call.
func (w *LoRAWorkspace) ForwardPrepared(b *LoRABatch) (*tensor.Tensor, error) {
	if b == nil || b.owner != w {
		w.x, w.xt = nil, nil
		return nil, fmt.Errorf("nn: incompatible prepared LoRA batch")
	}
	if err := w.checkInput(b.x); err != nil {
		return nil, err
	}
	return w.forwardAdapter(b.x, b.xt, b.projection)
}

// Prepare decodes the frozen NF4 base and saves the input and projection.
// The shared decode buffer is available to other layers after this call.
// Preparation discards any pending forward pass.
func (w *QLoRAWorkspace) Prepare(x *tensor.Tensor) (*LoRABatch, error) {
	if err := w.checkLayer(); err != nil {
		return nil, err
	}
	w.scratch.mu.Lock()
	defer w.scratch.mu.Unlock()
	w.decode()
	return w.inner.Prepare(x)
}

// ForwardPrepared evaluates the trainable adapter without decoding the
// base. [QLoRAWorkspace.Backward] only needs the base for input gradients.
func (w *QLoRAWorkspace) ForwardPrepared(b *LoRABatch) (*tensor.Tensor, error) {
	if err := w.checkLayer(); err != nil {
		return nil, err
	}
	return w.inner.ForwardPrepared(b)
}
