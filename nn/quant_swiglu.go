package nn

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// QuantSwiGLU is a SwiGLU feed-forward network whose three projections are kept quantized
// (QuantLinear) and dequantized in-kernel — the quantized twin of SwiGLU (§T149). Forward is
// the same computation, SiLU(x·Wgate) ⊙ (x·Wup) then ·Wdown, but each matmul runs on the active
// accelerator (or the CPU fallback) without materializing an f32 weight matrix.
type QuantSwiGLU struct {
	Gate *QuantLinear // In=dim, Out=hidden
	Up   *QuantLinear // In=dim, Out=hidden
	Down *QuantLinear // In=hidden, Out=dim
}

// Forward computes SwiGLU(x): SiLU(x·gate) ⊙ (x·up), projected down. x is [seq, dim] (f32 for
// the accelerator path).
func (s *QuantSwiGLU) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return s.forwardOn(ctx, x, quantProjectionBackend(ctx), nil)
}

// ForwardWithWorkspace reuses storage for one eager SwiGLU projection.
// The workspace must belong to this sequence. Its result may be overwritten
// by the next single projection that uses the workspace.
func (s *QuantSwiGLU) ForwardWithWorkspace(ctx *backend.Context, x *tensor.Tensor, work *QuantProjectionWorkspace) (*tensor.Tensor, error) {
	return s.forwardOn(ctx, x, quantProjectionBackend(ctx), work.forContext(ctx))
}

func (s *QuantSwiGLU) pairedQ4K(ctx *backend.Context, x *tensor.Tensor, projectionBackend backend.Backend) bool {
	return ctx != nil && ctx.Recorder == nil && ctx.Backend != nil &&
		ctx.Backend.Name() == backend.CPU && projectionBackend.Name() == backend.CPU &&
		x.Ndim() == 2 && x.Shape()[0] == 1 && x.Dtype() == tensor.F32 &&
		x.IsContiguous() &&
		s.Gate.QT == gguf.Q4_K && s.Up.QT == gguf.Q4_K &&
		s.Gate.In > 0 && s.Gate.Out > 0 && s.Gate.In == s.Up.In && s.Gate.Out == s.Up.Out
}

func (s *QuantSwiGLU) forwardOn(ctx *backend.Context, x *tensor.Tensor, projectionBackend backend.Backend, work *QuantProjectionWorkspace) (*tensor.Tensor, error) {
	if out := s.tryResidentSwiGLU(projectionBackend, x, work); out != nil {
		return out, nil
	}

	if work != nil && work.strictBatch && x.Ndim() == 2 && (x.Shape()[0] == 2 || x.Shape()[0] == 4) {
		if batch, ok := projectionBackend.(interface {
			QMatMulSwiGLUStrictBatch(*tensor.Tensor, [3]backend.ResidentWeight) (*tensor.Tensor, bool, error)
		}); ok {
			weights := [3]backend.ResidentWeight{s.Gate.prepareResident(projectionBackend),
				s.Up.prepareResident(projectionBackend), s.Down.prepareResident(projectionBackend)}
			if out, used, err := batch.QMatMulSwiGLUStrictBatch(x, weights); used || err != nil {
				return out, err
			}
		}
	}

	var gate, up *tensor.Tensor
	group, grouped, err := tryResidentQuantGroupOn(ctx, x, projectionBackend, []*QuantLinear{s.Gate, s.Up}, work)
	if err != nil {
		return nil, err
	}
	if grouped {
		gate, up = group[0], group[1]
	} else if s.pairedQ4K(ctx, x, projectionBackend) {
		if fuser, ok := projectionBackend.(backend.SwiGLUF32ChunkFuser); ok {
			gate, err = gguf.QMatMulPairApply(x, s.Gate.Weight, s.Up.Weight, gguf.Q4_K, s.Gate.Out, s.Gate.In, fuser.FuseSwiGLUF32Chunk)
			if err != nil {
				return nil, err
			}
			return s.Down.forwardOn(projectionBackend, gate, work)
		}
		gate, up, err = gguf.QMatMulPair(x, s.Gate.Weight, s.Up.Weight, gguf.Q4_K, s.Gate.Out, s.Gate.In)
	} else {
		gate, err = s.Gate.forwardOn(projectionBackend, x, nil)
	}
	if err != nil {
		return nil, err
	}
	if work != nil && work.strictBatch {
		fuser, ok := projectionBackend.(interface {
			FuseSwiGLUStrictBatch(gate, up *tensor.Tensor) bool
		})
		if !ok || !fuser.FuseSwiGLUStrictBatch(gate, up) {
			return nil, backend.ErrQuantUnsupported
		}
		return s.Down.forwardOn(projectionBackend, gate, work)
	}
	// In eager mode the projection backend may consume the private gate in place:
	// no public input aliases it, and the product is used exactly once by Down.
	// Recording retains the explicit ops so autograd observes the established
	// graph. A different context backend also retains the explicit route.
	if ctx != nil && ctx.Recorder == nil && ctx.Backend != nil &&
		ctx.Backend.Name() == projectionBackend.Name() {
		if fuser, ok := projectionBackend.(backend.SwiGLUInPlaceFuser); ok {
			if up == nil {
				up, err = s.Up.forwardOn(projectionBackend, x, nil)
				if err != nil {
					return nil, err
				}
			}
			if fuser.FuseSwiGLUInPlace(gate, up) {
				return s.Down.forwardOn(projectionBackend, gate, work)
			}
		}
	}
	//perfscan:ignore PS3038 quant-matmul-dominated FFN; SiLU dispatch not loop
	act, err := backend.Execute(ctx, backend.OpSiLU, []*tensor.Tensor{gate}, nil)
	if err != nil {
		return nil, err
	}
	if up == nil {
		up, err = s.Up.forwardOn(projectionBackend, x, nil)
		if err != nil {
			return nil, err
		}
	}
	//perfscan:ignore PS3038 quant-matmul-dominated FFN; Mul dispatch not loop
	h, err := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{act[0], up}, nil)
	if err != nil {
		return nil, err
	}
	return s.Down.forwardOn(projectionBackend, h[0], work)
}

func (s *QuantSwiGLU) tryResidentSwiGLU(b backend.Backend, x *tensor.Tensor, work *QuantProjectionWorkspace) *tensor.Tensor {
	if work == nil || x.Ndim() != 2 || x.Shape()[0] != 1 {
		return nil
	}
	fused, ok := b.(interface {
		QMatMulResidentSwiGLUInto(*tensor.Tensor, [3]backend.ResidentWeight, [3]*tensor.Tensor) bool
	})
	if !ok {
		return nil
	}
	handles := [3]backend.ResidentWeight{s.Gate.prepareResident(b), s.Up.prepareResident(b), s.Down.prepareResident(b)}
	if handles[0] == nil || handles[1] == nil || handles[2] == nil {
		return nil
	}
	out := [3]*tensor.Tensor{
		projectionBuffer(&work.group[0], s.Gate.Out),
		projectionBuffer(&work.group[1], s.Up.Out),
		projectionBuffer(&work.single, s.Down.Out),
	}
	if fused.QMatMulResidentSwiGLUInto(x, handles, out) {
		return out[2]
	}
	return nil
}

// Close frees any device-resident weight buffers held by the three projections. Idempotent.
func (s *QuantSwiGLU) Close() error {
	var first error
	for _, l := range []*QuantLinear{s.Gate, s.Up, s.Down} {
		if l != nil {
			if err := l.Close(); err != nil && first == nil {
				first = err
			}
		}
	}
	return first
}
