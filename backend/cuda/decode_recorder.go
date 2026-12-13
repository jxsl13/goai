//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/denseprojection"
)

// decodeRecorder adapts device operations to the shared model recorder. Its
// native recorder submits eagerly to the CUDA work stream.
type decodeRecorder struct{ r *Recorder }

var _ gpudecode.Recorder = decodeRecorder{}

func decodeBuffer(b gpudecode.Buffer) *DeviceF32 { return b.(*DeviceF32) }

func (c decodeRecorder) RMSNorm(x, g, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return c.r.RMSNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(o), rows, dim, eps)
}
func (c decodeRecorder) LayerNorm(x, g, b, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return c.r.LayerNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(b), decodeBuffer(o), rows, dim, eps)
}
func (c decodeRecorder) AddBias(x, b, o gpudecode.Buffer, rows, n int) error {
	return c.r.AddBias(decodeBuffer(x), decodeBuffer(b), decodeBuffer(o), rows, n)
}
func (c decodeRecorder) MatMul(a, b, cc gpudecode.Buffer, m, k, n int) error {
	return c.r.MatMul(decodeBuffer(a), decodeBuffer(b), decodeBuffer(cc), m, k, n)
}
func (c decodeRecorder) MatMulAcc(a, b, cc gpudecode.Buffer, m, k, n int) error {
	return c.r.MatMulAcc(decodeBuffer(a), decodeBuffer(b), decodeBuffer(cc), m, k, n)
}
func (c decodeRecorder) RoPE(q, inv, o gpudecode.Buffer, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return c.r.RoPE(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), seq, width, heads, hd, half, pos, posDiv)
}
func (c decodeRecorder) RoPEAt(q, inv, o gpudecode.Buffer, off, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return c.r.RoPEAt(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), off, seq, width, heads, hd, half, pos, posDiv)
}
func (c decodeRecorder) RoPEPair(qkv, inv gpudecode.Buffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, pos int, posDiv float32) error {
	return c.r.RoPEPair(decodeBuffer(qkv), decodeBuffer(inv), seq, stride, headsQ, offQ, headsK, offK, hd, half, pos, posDiv)
}
func (c decodeRecorder) RoPEPartialPair(qkv, inv gpudecode.Buffer, seq, stride, headsQ, offQ, headsK, offK, hd, rotaryDim, pos int, posDiv float32) error {
	return c.r.RoPEPartialPair(decodeBuffer(qkv), decodeBuffer(inv), seq, stride, headsQ, offQ, headsK, offK, hd, rotaryDim, pos, posDiv)
}
func (c decodeRecorder) Blit(src gpudecode.Buffer, srcOff int, dst gpudecode.Buffer, dstOff, n int) error {
	return c.r.Blit(decodeBuffer(src), srcOff, decodeBuffer(dst), dstOff, n)
}
func (c decodeRecorder) Copy2D(src gpudecode.Buffer, srcOff, srcStride int, dst gpudecode.Buffer, dstOff, dstStride, rows, rowFloats int) error {
	return c.r.Copy2D(decodeBuffer(src), srcOff, srcStride, decodeBuffer(dst), dstOff, dstStride, rows, rowFloats)
}
func (c decodeRecorder) MHA(q, k, v, o gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return c.r.MHA(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (c decodeRecorder) MHACap(q, k, v, o gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale, cap float32) error {
	return c.r.MHACap(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale, cap)
}
func (c decodeRecorder) MHAALiBi(q, k, v, o, slopes gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return c.r.MHAALiBi(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), decodeBuffer(slopes), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (c decodeRecorder) MHABias(q, k, v, o, bias gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return c.r.MHABias(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), decodeBuffer(bias), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (c decodeRecorder) MoEGate(logits, weights gpudecode.Buffer, rows, e, k, raw int, scale float32) error {
	return c.r.MoEGate(decodeBuffer(logits), decodeBuffer(weights), rows, e, k, raw, scale)
}
func (c decodeRecorder) RowAxpy(dst, src, arow gpudecode.Buffer, rows, cols int) error {
	return c.r.RowAxpy(decodeBuffer(dst), decodeBuffer(src), decodeBuffer(arow), rows, cols)
}
func (c decodeRecorder) MHARect(q, k, v, o gpudecode.Buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error {
	return c.r.MHARect(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), sq, sk, heads, kvHeads, dqk, dv, causal, window, scale)
}
func (c decodeRecorder) SSMStep(u, delta, a, b, cc, dskip, h, y gpudecode.Buffer, d, n int) error {
	return c.r.SSMStep(decodeBuffer(u), decodeBuffer(delta), decodeBuffer(a), decodeBuffer(b), decodeBuffer(cc), decodeBuffer(dskip), decodeBuffer(h), decodeBuffer(y), d, n)
}
func (c decodeRecorder) Conv1DStep(x, w, b, state, out gpudecode.Buffer, d, k int) error {
	return c.r.Conv1DStep(decodeBuffer(x), decodeBuffer(w), decodeBuffer(b), decodeBuffer(state), decodeBuffer(out), d, k)
}
func (c decodeRecorder) SSDStep(x, delta, a, b, cc, dskip, state, y gpudecode.Buffer, heads, headDim, groups, n int) error {
	return c.r.SSDStep(decodeBuffer(x), decodeBuffer(delta), decodeBuffer(a), decodeBuffer(b), decodeBuffer(cc), decodeBuffer(dskip), decodeBuffer(state), decodeBuffer(y), heads, headDim, groups, n)
}
func (c decodeRecorder) WKVStep(k, v, w, u, aa, bb, pp, out gpudecode.Buffer, d int) error {
	return c.r.WKVStep(decodeBuffer(k), decodeBuffer(v), decodeBuffer(w), decodeBuffer(u), decodeBuffer(aa), decodeBuffer(bb), decodeBuffer(pp), decodeBuffer(out), d)
}
func (c decodeRecorder) Unary(x, o gpudecode.Buffer, op int) error {
	return c.r.Unary(decodeBuffer(x), decodeBuffer(o), op)
}
func (c decodeRecorder) Binary(a, b, o gpudecode.Buffer, op int) error {
	return c.r.Binary(decodeBuffer(a), decodeBuffer(b), decodeBuffer(o), op)
}

// SwiGLUHalves fuses SwiGLU over the two halves of a column-fused gate|up buffer (§gate-up fusion):
// out[r,i] = silu(gu[r,i])·gu[r,hidden+i]. Satisfies the batched decoder so
// recordFFN can fuse ffn_gate|ffn_up into one GEMV + this op instead of two GEMVs + a Binary SwiGLU.
func (c decodeRecorder) SwiGLUHalves(gu, out gpudecode.Buffer, rows, hidden int) error {
	return c.r.SwiGLUHalves(decodeBuffer(gu), decodeBuffer(out), rows, hidden)
}

// GeGLUHalves fuses GeGLU over the halves of a column-fused gate|up buffer (Gemma): out[r,i] =
// GELU(gu[r,i])·gu[r,hidden+i]. Satisfies the decoder's optional geGLUHalvesRecorder.
func (c decodeRecorder) GeGLUHalves(gu, out gpudecode.Buffer, rows, hidden int) error {
	return c.r.GeGLUHalves(decodeBuffer(gu), decodeBuffer(out), rows, hidden)
}

// QMatMulResidentMoE routes a Q8 expert GEMV through the moeW-gated kernel (skips non-selected tokens'
// weight-stream, bit-identical to dense+RowAxpy-w0). Non-Q8 quant → dense QMatMulResident (correct).
func (c decodeRecorder) QMatMulResidentMoE(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, m int, moeGate gpudecode.Buffer, gateStride, ex int) error {
	switch rw := w.(type) {
	case *ResidentBQ8:
		return rw.QMatMulMoeInto(decodeBuffer(x), decodeBuffer(o), decodeBuffer(moeGate), m, gateStride, ex)
	case *ResidentBQ4K:
		return rw.QMatMulMoeInto(decodeBuffer(x), decodeBuffer(o), decodeBuffer(moeGate), m, gateStride, ex)
	}
	return c.QMatMulResident(x, w, o, m)
}

func (c decodeRecorder) QMatMulResident(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, m int) error {
	switch rw := w.(type) {
	case *denseprojection.Projection:
		return rw.Record(c, x, o, m)
	case *ResidentBQ8:
		return c.r.QMatMulResident(decodeBuffer(x), rw, decodeBuffer(o), m) // Q8: GEMV decode + int8-tensor-core MMQ prefill
	case *ResidentBQ4K:
		return c.r.QMatMulResidentQ4K(decodeBuffer(x), rw, decodeBuffer(o), m) // Q4_K: aggressive-quant decode GEMV + tensor-core prefill
	case *ResidentBQ6K:
		return c.r.QMatMulResidentQ6K(decodeBuffer(x), rw, decodeBuffer(o), m) // Q6_K: 6-bit k-quant decode GEMV + tensor-core prefill
	case *ResidentBQ5K:
		return c.r.QMatMulResidentQ5K(decodeBuffer(x), rw, decodeBuffer(o), m) // Q5_K: 5-bit k-quant decode GEMV + tensor-core prefill
	case *ResidentBQ2K:
		return c.r.QMatMulResidentQ2K(decodeBuffer(x), rw, decodeBuffer(o), m) // Q2_K: 2-bit k-quant (0.25 B/w) decode GEMV + tensor-core prefill
	case *ResidentBQ3K:
		return c.r.QMatMulResidentQ3K(decodeBuffer(x), rw, decodeBuffer(o), m) // Q3_K: 3-bit k-quant decode GEMV + tensor-core prefill
	default:
		return fmt.Errorf("cuda: QMatMulResident: unsupported resident weight %T", w)
	}
}

// QMatMulResidentAcc fuses the residual add into the resident quant GEMV (dst += x·dequant(w), beta=1)
// for the decode epilogue. All K-quants + Q8 are wired (Q8/Q4_K/Q6_K/Q5_K/Q2_K/Q3_K — the mixes
// spread projections across these); other formats return gpudecode.ErrQuantAccUnsupported → GEMV+Binary fallback.
func (c decodeRecorder) QMatMulResidentAcc(x gpudecode.Buffer, w gpudecode.Weight, dst gpudecode.Buffer, m int) error {
	switch rw := w.(type) {
	case *ResidentBQ8:
		return c.r.QMatMulResidentAcc(decodeBuffer(x), rw, decodeBuffer(dst), m)
	case *ResidentBQ4K:
		return c.r.QMatMulResidentAccQ4K(decodeBuffer(x), rw, decodeBuffer(dst), m)
	case *ResidentBQ6K:
		return c.r.QMatMulResidentAccQ6K(decodeBuffer(x), rw, decodeBuffer(dst), m)
	case *ResidentBQ5K:
		return c.r.QMatMulResidentAccQ5K(decodeBuffer(x), rw, decodeBuffer(dst), m)
	case *ResidentBQ2K:
		return c.r.QMatMulResidentAccQ2K(decodeBuffer(x), rw, decodeBuffer(dst), m)
	case *ResidentBQ3K:
		return c.r.QMatMulResidentAccQ3K(decodeBuffer(x), rw, decodeBuffer(dst), m)
	}
	return gpudecode.ErrQuantAccUnsupported
}

func (c decodeRecorder) Commit() error { return c.r.Commit() }
func (c decodeRecorder) Wait() error   { return c.r.Wait() }
func (c decodeRecorder) Finish() error { return c.r.Finish() }
func (c decodeRecorder) Free()         { c.r.Free() }
