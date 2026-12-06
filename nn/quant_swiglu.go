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
	projectionBackend := backend.Default()
	var gate, up *tensor.Tensor
	var err error
	group, grouped, err := TryResidentQuantGroup(ctx, x, s.Gate, s.Up)
	if err != nil {
		return nil, err
	}
	pairedQ4K := ctx != nil && ctx.Recorder == nil && ctx.Backend != nil &&
		ctx.Backend.Name() == backend.CPU && projectionBackend.Name() == backend.CPU &&
		x.Ndim() == 2 && x.Shape()[0] == 1 && x.Dtype() == tensor.F32 &&
		x.IsContiguous() && x.Offset() == 0 &&
		s.Gate.QT == gguf.Q4_K && s.Up.QT == gguf.Q4_K &&
		s.Gate.In == s.Up.In && s.Gate.Out == s.Up.Out
	if grouped {
		gate, up = group[0], group[1]
	} else if pairedQ4K {
		if fuser, ok := projectionBackend.(backend.SwiGLUF32ChunkFuser); ok {
			gate, err = gguf.QMatMulPairApply(x, s.Gate.Weight, s.Up.Weight, gguf.Q4_K, s.Gate.Out, s.Gate.In, fuser.FuseSwiGLUF32Chunk)
			if err != nil {
				return nil, err
			}
			return s.Down.Forward(ctx, gate)
		}
		gate, up, err = gguf.QMatMulPair(x, s.Gate.Weight, s.Up.Weight, gguf.Q4_K, s.Gate.Out, s.Gate.In)
	} else {
		gate, err = s.Gate.Forward(ctx, x)
	}
	if err != nil {
		return nil, err
	}
	// QuantLinear projections execute on the registered default backend. In
	// eager mode that backend may consume the private gate projection in place:
	// no public input aliases it, and the product is used exactly once by Down.
	// Recording retains the explicit ops so autograd observes the established
	// graph. A different context backend also retains the explicit route.
	if ctx != nil && ctx.Recorder == nil && ctx.Backend != nil &&
		ctx.Backend.Name() == projectionBackend.Name() {
		if fuser, ok := projectionBackend.(backend.SwiGLUInPlaceFuser); ok {
			if up == nil {
				up, err = s.Up.Forward(ctx, x)
				if err != nil {
					return nil, err
				}
			}
			if fuser.FuseSwiGLUInPlace(gate, up) {
				return s.Down.Forward(ctx, gate)
			}
		}
	}
	//perfscan:ignore PS3038 quant-matmul-dominated FFN; SiLU dispatch not loop
	act, err := backend.Execute(ctx, backend.OpSiLU, []*tensor.Tensor{gate}, nil)
	if err != nil {
		return nil, err
	}
	if up == nil {
		up, err = s.Up.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
	}
	//perfscan:ignore PS3038 quant-matmul-dominated FFN; Mul dispatch not loop
	h, err := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{act[0], up}, nil)
	if err != nil {
		return nil, err
	}
	return s.Down.Forward(ctx, h[0])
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
