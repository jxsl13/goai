package vision

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type vitInferenceSessionBackend interface {
	NewViTInferenceSessionF32([]*tensor.Tensor, backend.ViTLossAndGradAttrs) (backend.ViTInferenceSession, bool, error)
}

// ViTInferenceSession runs fixed-batch forwards with a snapshot of the
// model weights. An accelerator can keep the snapshot on its device.
// Close releases the session's resources.
type ViTInferenceSession struct {
	mu       sync.Mutex
	batch    int
	patcher  ViT
	patches  *tensor.Tensor
	resident backend.ViTInferenceSession
	portable *ViT
	ctx      *backend.Context
}

// NewInferenceSession captures a graph-compatible model's F32 weights. Accelerated backends
// can keep the snapshot resident. Later changes to the model's parameters
// leave the session's weights intact. Close the session when it is finished.
func (m *ViT) NewInferenceSession(ctx *backend.Context, batch int) (*ViTInferenceSession, error) {
	if m == nil || batch <= 0 {
		return nil, fmt.Errorf("vision: ViT inference session needs a model and a positive batch size")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil || ctx.Recorder != nil {
		return nil, fmt.Errorf("vision: ViT inference session needs an eager context with a backend")
	}
	attrs, eligible := m.graphAttrs(batch)
	if !eligible || batch > math.MaxInt/attrs.Patches/attrs.PatchDim/4 {
		return nil, fmt.Errorf("vision: unsupported ViT inference session geometry")
	}
	grid := m.size / m.Patch
	if grid <= 0 || grid*grid != attrs.Patches || m.channels*m.Patch*m.Patch != attrs.PatchDim {
		return nil, fmt.Errorf("vision: ViT inference session patch geometry differs from the model")
	}
	if accelerated, ok := ctx.Backend.(vitInferenceSessionBackend); ok && !vitGraphHasOverrides(ctx) {
		patches := tensor.New(tensor.F32, tensor.Shape{batch * attrs.Patches, attrs.PatchDim})
		in := append([]*tensor.Tensor{patches, nil}, m.Params()...)
		resident, supported, err := accelerated.NewViTInferenceSessionF32(in, attrs)
		if err != nil {
			return nil, err
		}
		if supported {
			if resident == nil {
				return nil, fmt.Errorf("vision: backend returned a nil ViT inference session")
			}
			return &ViTInferenceSession{
				batch:    batch,
				patcher:  ViT{Patch: m.Patch, channels: m.channels, size: m.size},
				patches:  patches,
				resident: resident,
			}, nil
		}
	}

	snapshot, err := m.inferenceSnapshot(attrs)
	if err != nil {
		return nil, err
	}
	return &ViTInferenceSession{batch: batch, portable: snapshot, ctx: ctx.WithBackend(ctx.Backend)}, nil
}

func (m *ViT) inferenceSnapshot(attrs backend.ViTLossAndGradAttrs) (*ViT, error) {
	snapshot, err := NewViT(m.channels, m.size, attrs.Classes, 0,
		WithViTPatch(m.Patch), WithViTDim(attrs.Dim), WithViTDepth(attrs.Depth),
		WithViTHeads(attrs.Heads), WithViTMLP(attrs.Hidden))
	if err != nil {
		return nil, err
	}
	src, dst := m.Params(), snapshot.Params()
	if len(src) != len(dst) {
		return nil, fmt.Errorf("vision: unsupported ViT inference session parameter list")
	}
	for i, t := range src {
		if t == nil || t.Dtype() != tensor.F32 || !t.Shape().Equal(dst[i].Shape()) {
			return nil, fmt.Errorf("vision: unsupported ViT inference session parameter %d", i)
		}
		copy(dst[i].Storage().F32(), t.Contiguous().Storage().F32()[:t.Numel()])
	}
	for _, block := range snapshot.Blocks {
		block.ln1.Eps, block.ln2.Eps = attrs.Eps1, attrs.Eps2
	}
	snapshot.Norm.Eps = attrs.FinalEps
	return snapshot, nil
}

// Forward computes class logits for the configured batch of NCHW images.
func (s *ViTInferenceSession) Forward(images *tensor.Tensor) (*tensor.Tensor, error) {
	if s == nil || images == nil {
		return nil, fmt.Errorf("vision: ViT inference needs a session and images")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.portable == nil && s.resident == nil {
		return nil, fmt.Errorf("vision: ViT inference session is closed")
	}
	if images.Ndim() != 4 || images.Shape()[0] != s.batch {
		return nil, fmt.Errorf("vision: ViT inference session expects %d NCHW images", s.batch)
	}
	if s.portable != nil {
		return s.portable.Forward(s.ctx, images)
	}
	if err := s.patcher.patchifyBatchInto(s.patches, images); err != nil {
		return nil, err
	}
	return s.resident.Forward(s.patches)
}

// Close releases the resident weights and buffers. It is safe to call again.
func (s *ViTInferenceSession) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var err error
	if s.resident != nil {
		err = s.resident.Close()
		s.resident = nil
	}
	s.patches = nil
	s.portable = nil
	s.ctx = nil
	return err
}
