package nn

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// QuantLinear is a linear layer y = x·dequant(W)ᵀ whose weight W [Out, In] is kept in its ggml
// block-quantized byte form and NEVER materialized as a full-precision matrix — the memory
// saving that is the whole point of a quantized model. Forward dequantizes on the fly: it runs
// on the active accelerator when that backend implements backend.QuantMatMuler for this quant
// type (GPU quantized inference, §T142), and otherwise on the CPU reference (gguf.QMatMul),
// with matching results. There is no bias (ggml's linear layers carry none).
type QuantLinear struct {
	Weight []byte         // W [Out, In] in the ggml block layout for QT (row-major, In innermost)
	QT     gguf.QuantType // ggml quant type (Q8_0 / Q4_K / Q6_K / …)
	In     int            // input features (the weight's inner dimension K)
	Out    int            // output features (the weight's outer dimension N)

	// lazy device-resident weight cache: on the first Forward, if the active backend can hold the
	// weight resident (backend.ResidentQuantMatMuler), it is uploaded once and reused across every
	// subsequent call — the decode-loop perf lever (§T154). Never populated when there is no such
	// backend; freed by Close.
	resOnce sync.Once
	res     backend.ResidentWeight
}

// Forward computes y[M,Out] = x[M,In] · dequant(W)ᵀ. It prefers the active backend's accelerated
// quantized matmul, falling back to the CPU path when the backend does not implement one or does
// not accelerate this quant type — so the same call transparently runs on GPU or CPU. A real
// (non-"unsupported") accelerator error propagates rather than being masked by the fallback.
func (q *QuantLinear) Forward(_ *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return q.forwardOn(nil, x)
}

// forwardOn uses one backend for the resident attempt and any per-call fallback.
// A nil backend resolves the application preference after checking the input.
func (q *QuantLinear) forwardOn(b backend.Backend, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != q.In {
		return nil, fmt.Errorf("nn: QuantLinear x must be [M,%d], got %v", q.In, x.Shape())
	}
	if b == nil {
		b = backend.Default()
	}
	q.prepareResident(b)
	if q.res != nil {
		return q.res.QMatMul(asF32(x))
	}
	if qm, ok := b.(backend.QuantMatMuler); ok {
		y, err := qm.QMatMul(asF32(x), q.Weight, uint32(q.QT), q.Out, q.In)
		if err == nil {
			return y, nil
		}
		if !errors.Is(err, backend.ErrQuantUnsupported) {
			return nil, err // a genuine accelerator failure, not a missing capability
		}
		// quant type not accelerated on this backend → fall through to the CPU reference
	}
	return gguf.QMatMul(x, q.Weight, q.QT, q.Out, q.In)
}

func (q *QuantLinear) prepareResident(b backend.Backend) {
	// Once: try to make the weight device-resident (uploaded a single time). Reused every call after.
	q.resOnce.Do(func() {
		if rb, ok := b.(backend.ResidentQuantMatMuler); ok {
			if rw, err := rb.UploadQuant(q.Weight, uint32(q.QT), q.Out, q.In); err == nil {
				q.res = rw
			}
		}
	})
}

// TryResidentBF16Group runs two or three independent BF16 projections
// together when the active CPU backend can schedule their resident tiles.
// The second result reports whether the group ran.
func TryResidentBF16Group(ctx *backend.Context, x *tensor.Tensor, weights ...*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	return tryResidentProjectionGroup(ctx, x, backend.CPU, nil, weights)
}

// TryResidentQuantGroup uses a shared activation for eager CPU projections.
func TryResidentQuantGroup(ctx *backend.Context, x *tensor.Tensor, weights ...*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	return tryResidentQuantGroupOn(ctx, x, nil, weights)
}

func tryResidentQuantGroupOn(ctx *backend.Context, x *tensor.Tensor, b backend.Backend, weights []*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	name := backend.CPU
	if ctx != nil && ctx.Backend != nil && ctx.Backend.Name() == backend.CPUQ8K {
		name = backend.CPUQ8K
	}
	return tryResidentProjectionGroup(ctx, x, name, b, weights)
}

func tryResidentProjectionGroup(ctx *backend.Context, x *tensor.Tensor, name backend.Name, b backend.Backend, weights []*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	var outs [3]*tensor.Tensor
	if ctx == nil || ctx.Recorder != nil || ctx.Backend == nil || ctx.Backend.Name() != name ||
		x == nil || x.Ndim() != 2 || x.Shape()[0] <= 0 || x.Dtype() != tensor.F32 || !x.IsContiguous() ||
		len(weights) < 2 || len(weights) > len(outs) {
		return outs, false, nil
	}
	if b == nil {
		b = backend.Default()
	}
	grouper, ok := b.(backend.ResidentQuantMatMulGrouper)
	if !ok || b.Name() != name {
		return outs, false, nil
	}
	if rows := x.Shape()[0]; rows != 1 {
		quant, quantOK := grouper.(interface{ SupportsResidentQuantGroupRows(int) bool })
		bf16, bf16OK := grouper.(interface{ SupportsResidentBF16GroupRows(int) bool })
		if !(quantOK && quant.SupportsResidentQuantGroupRows(rows)) &&
			!(bf16OK && bf16.SupportsResidentBF16GroupRows(rows)) {
			return outs, false, nil
		}
	}
	for _, weight := range weights {
		if weight == nil || weight.In != x.Shape()[1] {
			return outs, false, nil
		}
		if name == backend.CPU && weight.QT != gguf.BF16 ||
			name == backend.CPUQ8K && weight.QT != gguf.Q4_K && weight.QT != gguf.Q6_K {
			return outs, false, nil
		}
	}
	var resident [3]backend.ResidentWeight
	for i, weight := range weights {
		weight.prepareResident(b)
		resident[i] = weight.res
		if resident[i] == nil {
			return outs, false, nil
		}
	}
	return grouper.QMatMulResidentGroup(x, resident[:len(weights)])
}

// ResidentBF16ProjectionsFinite reports whether the CPU resident backend
// proves all the given BF16 projections are finite for one F32 input row.
func ResidentBF16ProjectionsFinite(x *tensor.Tensor, weights ...*QuantLinear) bool {
	b := backend.Default()
	if b.Name() != backend.CPU || x == nil || x.Ndim() != 2 ||
		x.Shape()[0] != 1 || x.Dtype() != tensor.F32 || !x.IsContiguous() {
		return false
	}
	k := x.Shape()[1]
	var maxBits uint32
	for _, v := range x.Storage().F32()[x.Offset():][:k] {
		maxBits = max(maxBits, math.Float32bits(v)&0x7fffffff)
	}
	if maxBits >= 0x7f800000 {
		return false
	}
	maxInput := float64(math.Float32frombits(maxBits))
	for _, w := range weights {
		if w == nil || w.QT != gguf.BF16 || w.In != k {
			return false
		}
		w.prepareResident(b)
		bound, ok := w.res.(interface {
			CanBoundF32Projection(maxInput float64, inputs, outputs int) bool
		})
		if !ok || !bound.CanBoundF32Projection(maxInput, w.In, w.Out) {
			return false
		}
	}
	return len(weights) > 0
}

// Close frees the device-resident weight buffer if one was uploaded. Idempotent; after Close the
// next Forward runs the per-call path again (no re-upload attempt, the once already fired).
func (q *QuantLinear) Close() error {
	if q.res != nil {
		err := q.res.Close()
		q.res = nil
		return err
	}
	return nil
}

// asF32 returns x as a contiguous F32 tensor (the accelerator quantized-matmul kernels are
// f32-only), copying only when x is not already F32.
func asF32(x *tensor.Tensor) *tensor.Tensor {
	if x.Dtype() == tensor.F32 {
		return x.Contiguous()
	}
	out := tensor.New(tensor.F32, x.Shape())
	dst := out.Storage().F32()
	n := x.Numel()
	// F64 is the common non-F32 activation dtype; read its contiguous backing
	// slice directly instead of the per-element AtF64(Unravel) dispatch. The
	// narrowing is bit-identical (float32(f64), exactly x.AtF64's F64 path).
	// F16/BF16 and strided/offset views fall through to the general path.
	if x.IsContiguous() && x.Offset() == 0 && x.Dtype() == tensor.F64 {
		src := x.Storage().F64()
		for i := range n {
			dst[i] = float32(src[i])
		}
		return out
	}
	for i := range n {
		dst[i] = float32(x.AtF64(tensor.Unravel(i, x.Shape())...))
	}
	return out
}
