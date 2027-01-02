package nn

import (
	"errors"
	"fmt"
	"math"
	"reflect"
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

	// Each backend can prepare its own resident weight once. Close releases all
	// handles after callers finish using the layer.
	mappedPages  []byte
	mappedOffset int
	resMu        sync.RWMutex
	res          map[backend.Backend]backend.ResidentWeight
	closed       bool
}

// NewMappedQuantLinear borrows an encoded matrix and the file pages covering it.
// Pages and offset must identify the same bytes as q.Data, as returned by
// [gguf.RawFileHandle.MappedTensorPages]. Keep the mapping open until Close.
func NewMappedQuantLinear(q gguf.QuantTensor, pages []byte, offset int) (*QuantLinear, error) {
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, err
	}
	if len(q.Data) == 0 || offset < 0 || offset > len(pages)-len(q.Data) ||
		&pages[offset] != &q.Data[0] {
		return nil, fmt.Errorf("nn: mapped quantized matrix does not match its file pages")
	}
	return &QuantLinear{
		Weight: q.Data, QT: gguf.QuantType(q.GGType), In: q.Shape[1], Out: q.Shape[0],
		mappedPages: pages, mappedOffset: offset,
	}, nil
}

// Forward computes y[M,Out] = x[M,In] · dequant(W)ᵀ. It prefers the active backend's accelerated
// quantized matmul, falling back to the CPU path when the backend does not implement one or does
// not accelerate this quant type — so the same call transparently runs on GPU or CPU. A real
// (non-"unsupported") accelerator error propagates rather than being masked by the fallback.
func (q *QuantLinear) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return q.forwardOn(quantProjectionBackend(ctx), x, nil)
}

func quantProjectionBackend(ctx *backend.Context) backend.Backend {
	if ctx != nil && ctx.Backend != nil {
		return ctx.Backend
	}
	return backend.Default()
}

func (q *QuantLinear) forwardOn(b backend.Backend, x *tensor.Tensor, work *QuantProjectionWorkspace) (*tensor.Tensor, error) {
	if x.Ndim() != 2 || x.Shape()[1] != q.In {
		return nil, fmt.Errorf("nn: QuantLinear x must be [M,%d], got %v", q.In, x.Shape())
	}
	if work != nil && work.strictBatch {
		strict, ok := q.prepareResident(b).(interface {
			QMatMulStrictBatch(x, reuse *tensor.Tensor) (*tensor.Tensor, error)
		})
		if ok {
			out, err := strict.QMatMulStrictBatch(asF32(x), work.single)
			if err == nil {
				work.single = out
			}
			return out, err
		}
		if direct, ok := b.(interface {
			QMatMulStrictBatch(*tensor.Tensor, []byte, uint32, int, int) (*tensor.Tensor, error)
		}); ok {
			return direct.QMatMulStrictBatch(asF32(x), q.Weight, uint32(q.QT), q.Out, q.In)
		}
		return nil, backend.ErrQuantUnsupported
	}
	if w := q.prepareResident(b); w != nil {
		input := asF32(x)
		if work != nil && x.Shape()[0] == 1 {
			if into, ok := w.(residentProjectionInto); ok {
				dst := projectionBuffer(&work.single, q.Out)
				if err := into.QMatMulInto(input, dst); err == nil {
					return dst, nil
				} else if !errors.Is(err, backend.ErrQuantUnsupported) {
					return nil, err
				}
			}
		}
		y, err := w.QMatMul(input)
		if !errors.Is(err, backend.ErrQuantUnsupported) {
			return y, err
		}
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

func (q *QuantLinear) prepareResident(b backend.Backend) backend.ResidentWeight {
	rb, ok := b.(backend.ResidentQuantMatMuler)
	if !ok || !reflect.ValueOf(b).Comparable() {
		return nil
	}
	q.resMu.RLock()
	w, seen := q.res[b]
	q.resMu.RUnlock()
	if seen {
		return w
	}
	q.resMu.Lock()
	defer q.resMu.Unlock()
	if q.closed {
		return nil
	}
	if w, seen := q.res[b]; seen {
		return w
	}
	var err error
	if mapper, ok := b.(interface {
		MapQuant(pages []byte, offset int, quantType uint32, n, k int) (backend.ResidentWeight, error)
	}); ok && len(q.mappedPages) > 0 {
		w, err = mapper.MapQuant(q.mappedPages, q.mappedOffset, uint32(q.QT), q.Out, q.In)
	}
	if w == nil {
		w, err = rb.UploadQuant(q.Weight, uint32(q.QT), q.Out, q.In)
	}
	if err != nil {
		w = nil
	}
	if q.res == nil {
		q.res = make(map[backend.Backend]backend.ResidentWeight)
	}
	q.res[b] = w
	return w
}

// TryResidentBF16Group runs two or three independent BF16 projections
// together when the active CPU backend can schedule their resident tiles.
// The second result reports whether the group ran.
func TryResidentBF16Group(ctx *backend.Context, x *tensor.Tensor, weights ...*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	return tryResidentProjectionGroup(ctx, x, backend.CPU, nil, weights, nil)
}

var tryCPUQ8Group func(*backend.Context, *tensor.Tensor, backend.Backend, []*QuantLinear) ([3]*tensor.Tensor, bool)

// TryResidentQuantGroup uses a shared activation for eager projections.
// Short CPU Q8_0 groups can use their original GGUF storage directly.
func TryResidentQuantGroup(ctx *backend.Context, x *tensor.Tensor, weights ...*QuantLinear) ([3]*tensor.Tensor, bool, error) {
	return tryResidentQuantGroupOn(ctx, x, nil, weights, nil)
}

func tryResidentQuantGroupOn(ctx *backend.Context, x *tensor.Tensor, b backend.Backend, weights []*QuantLinear, work *QuantProjectionWorkspace) ([3]*tensor.Tensor, bool, error) {
	name := backend.CPU
	if ctx != nil && ctx.Backend != nil {
		switch ctx.Backend.Name() {
		case backend.CPUQ8K, backend.Metal:
			name = ctx.Backend.Name()
		}
	}
	if work == nil && tryCPUQ8Group != nil && name == backend.CPU && len(weights) > 0 && weights[0] != nil && weights[0].QT == gguf.Q8_0 {
		if out, ok := tryCPUQ8Group(ctx, x, b, weights); ok {
			return out, true, nil
		}
	}
	out, used, err := tryResidentProjectionGroup(ctx, x, name, b, weights, work)
	if !used && err == nil && work != nil && work.strictBatch {
		err = backend.ErrQuantUnsupported
	}
	return out, used, err
}

func tryResidentProjectionGroup(ctx *backend.Context, x *tensor.Tensor, name backend.Name, b backend.Backend, weights []*QuantLinear, work *QuantProjectionWorkspace) ([3]*tensor.Tensor, bool, error) {
	var outs [3]*tensor.Tensor
	if ctx == nil || ctx.Recorder != nil || ctx.Backend == nil || ctx.Backend.Name() != name ||
		x == nil || x.Ndim() != 2 || x.Shape()[0] <= 0 || x.Dtype() != tensor.F32 || !x.IsContiguous() ||
		len(weights) < 2 || len(weights) > len(outs) {
		return outs, false, nil
	}
	if b == nil {
		b = ctx.Backend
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
	// IQ4_XS stays in GGUF storage. Each strict projection can still
	// share unpacking across the prompt, with a private output per weight.
	if name == backend.CPUQ8K && work != nil && work.strictBatch && len(weights) == 2 &&
		weights[0] != nil && weights[1] != nil && weights[0].QT == gguf.IQ4_XS && weights[1].QT == gguf.IQ4_XS {
		for i, w := range weights {
			y, err := w.forwardOn(b, x, NewStrictBatchProjectionWorkspace())
			if err != nil {
				return [3]*tensor.Tensor{}, false, err
			}
			outs[i] = y
		}
		return outs, true, nil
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
		resident[i] = weight.prepareResident(b)
		if resident[i] == nil {
			return outs, false, nil
		}
	}
	if work != nil && x.Shape()[0] == 1 {
		if into, ok := grouper.(residentProjectionGroupInto); ok {
			for i, weight := range weights {
				outs[i] = projectionBuffer(&work.group[i], weight.Out)
			}
			used, err := into.QMatMulResidentGroupInto(x, resident[:len(weights)], outs)
			if used || err != nil {
				return outs, used, err
			}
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
		bound, ok := w.prepareResident(b).(interface {
			CanBoundF32Projection(maxInput float64, inputs, outputs int) bool
		})
		if !ok || !bound.CanBoundF32Projection(maxInput, w.In, w.Out) {
			return false
		}
	}
	return len(weights) > 0
}

// Close releases the resident weights. Call it after concurrent forwards have
// finished. It is idempotent and subsequent calls to Forward use the per-call path.
func (q *QuantLinear) Close() error {
	q.resMu.Lock()
	defer q.resMu.Unlock()
	q.closed = true
	var err error
	for _, w := range q.res {
		if w != nil {
			if closeErr := w.Close(); err == nil {
				err = closeErr
			}
		}
	}
	q.res = nil
	return err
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
