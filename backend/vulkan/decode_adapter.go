//go:build vulkan && cgo

package vulkan

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/denseprojection"
)

var _ gpudecode.RecorderFactory = Backend{}

// NewDecodeBuffer uploads float32 data for a resident decoder.
func (Backend) NewDecodeBuffer(data []float32) (gpudecode.Buffer, error) {
	b, err := NewDeviceBufferF32(data)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// NewDecodeRecorder starts recording work on the Vulkan device.
func (Backend) NewDecodeRecorder() (gpudecode.Recorder, error) {
	r, err := NewRecorder()
	if err != nil {
		return nil, err
	}
	return decodeRecorder{r}, nil
}

type decodeRecorder struct{ r *Recorder }

func (v decodeRecorder) RMSNorm(x, g, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return v.r.RMSNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(o), rows, dim, eps)
}
func (v decodeRecorder) RMSNormProjection(x, gain gpudecode.Buffer, w gpudecode.Weight, norm, out gpudecode.Buffer, eps float32) (bool, error) {
	weight, ok := w.(*ResidentQWeight)
	if !ok {
		return false, nil
	}
	return v.r.RMSNormProjection(decodeBuffer(x), decodeBuffer(gain), weight, decodeBuffer(norm), decodeBuffer(out), eps)
}
func (v decodeRecorder) RMSNormMatVec(x, gain, weights, norm, out gpudecode.Buffer, k, n int, eps float32) (bool, error) {
	return v.r.RMSNormMatVec(decodeBuffer(x), decodeBuffer(gain), decodeBuffer(weights), decodeBuffer(norm), decodeBuffer(out), k, n, eps)
}

func (v decodeRecorder) LayerNorm(x, g, b, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return v.r.LayerNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(b), decodeBuffer(o), rows, dim, eps)
}
func (v decodeRecorder) AddBias(x, b, o gpudecode.Buffer, rows, n int) error {
	return v.r.AddBias(decodeBuffer(x), decodeBuffer(b), decodeBuffer(o), rows, n)
}
func (v decodeRecorder) MatMul(a, b, c gpudecode.Buffer, m, k, n int) error {
	return v.r.MatMul(decodeBuffer(a), decodeBuffer(b), decodeBuffer(c), m, k, n)
}
func (v decodeRecorder) MatMulAcc(a, b, c gpudecode.Buffer, m, k, n int) error {
	return v.r.MatMulAcc(decodeBuffer(a), decodeBuffer(b), decodeBuffer(c), m, k, n)
}
func (v decodeRecorder) RoPE(q, inv, o gpudecode.Buffer, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return v.r.RoPE(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), seq, width, heads, hd, half, pos, posDiv)
}
func (v decodeRecorder) RoPEAt(q, inv, o gpudecode.Buffer, off, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return v.r.RoPEAt(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), off, seq, width, heads, hd, half, pos, posDiv)
}
func (v decodeRecorder) RoPEPair(qkv, inv gpudecode.Buffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, pos int, posDiv float32) error {
	return v.r.RoPEPair(decodeBuffer(qkv), decodeBuffer(inv), seq, stride, headsQ, offQ, headsK, offK, hd, half, pos, posDiv)
}
func (v decodeRecorder) Blit(src gpudecode.Buffer, srcOff int, dst gpudecode.Buffer, dstOff, n int) error {
	return v.r.Blit(decodeBuffer(src), srcOff, decodeBuffer(dst), dstOff, n)
}
func (v decodeRecorder) Copy2D(src gpudecode.Buffer, srcOff, srcStride int, dst gpudecode.Buffer, dstOff, dstStride, rows, rowFloats int) error {
	return v.r.Copy2D(decodeBuffer(src), srcOff, srcStride, decodeBuffer(dst), dstOff, dstStride, rows, rowFloats)
}
func (v decodeRecorder) MHA(q, k, va, o gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return v.r.MHA(decodeBuffer(q), decodeBuffer(k), decodeBuffer(va), decodeBuffer(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (v decodeRecorder) Unary(x, o gpudecode.Buffer, op int) error {
	if op == gpudecode.UnarySigmoid {
		op = unarySigmoid
	}
	return v.r.Unary(decodeBuffer(x), decodeBuffer(o), op)
}
func (v decodeRecorder) Binary(a, b, o gpudecode.Buffer, op int) error {
	return v.r.Binary(decodeBuffer(a), decodeBuffer(b), decodeBuffer(o), op)
}
func (v decodeRecorder) QMatMulResident(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, m int) error {
	switch weight := w.(type) {
	case *denseprojection.Projection:
		return weight.Record(v, x, o, m)
	case *ResidentQWeight:
		return v.r.QMatMulResident(decodeBuffer(x), weight, decodeBuffer(o), m)
	default:
		return fmt.Errorf("vulkan: unsupported resident weight %T", w)
	}
}
func (v decodeRecorder) Commit() error { return v.r.Commit() }
func (v decodeRecorder) Wait() error   { return v.r.Wait() }
func (v decodeRecorder) Finish() error { return v.r.Finish() }
func (v decodeRecorder) Free()         { v.r.Free() }

func decodeBuffer(b gpudecode.Buffer) *DeviceBuffer { return b.(*DeviceBuffer) }

// UploadDecodeWeight uploads a quantized projection for the decode recorder.
func (Backend) UploadDecodeWeight(weight []byte, qt uint32, n, k int) (gpudecode.Weight, error) {
	switch format := gguf.QuantType(qt); format {
	case gguf.F16, gguf.F32:
		dense, err := denseprojection.Upload(weight, format, n, k, Backend{}.NewDecodeBuffer)
		if err != nil {
			return nil, err
		}
		return dense, nil
	}

	rw, err := Backend{}.UploadQuant(weight, qt, n, k)
	if err != nil {
		return nil, err
	}
	return rw.(*ResidentQWeight), nil
}
