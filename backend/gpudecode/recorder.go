package gpudecode

import "errors"

// Buffer is device-resident storage owned by its caller.
type Buffer interface {
	UploadF32([]float32) error
	DownloadF32([]float32) error
	Release()
}

// Weight is a device-resident quantized projection.
type Weight interface{ Close() error }

// ErrQuantAccUnsupported requests the separate multiply and residual-add operations.
var ErrQuantAccUnsupported = errors.New("gpudecode: no fused residual addition for this weight format")

// Recorder batches a decoder's operations for a device. Optional capabilities
// extend this contract without changing the common execution path.
type Recorder interface {
	RMSNorm(x, g, o Buffer, rows, dim int, eps float32) error
	LayerNorm(x, g, b, o Buffer, rows, dim int, eps float32) error
	AddBias(x, b, o Buffer, rows, n int) error
	MatMul(a, b, c Buffer, m, k, n int) error
	// MatMulAcc records c += a·b — the residual-add epilogue (§T613): the projection lands
	// directly in the running residual stream, saving the separate elementwise-add dispatch.
	MatMulAcc(a, b, c Buffer, m, k, n int) error
	RoPE(q, inv, o Buffer, seq, width, heads, hd, half, pos int, posDiv float32) error
	// RoPEAt rotates a sub-row view living at float-element offset `off` inside a wider
	// Buffer — the q/k bands of a fused QKV projection output (§T613). width acts as the
	// ROW STRIDE; only the first heads·hd columns of each row are rotated, in place.
	RoPEAt(q, inv, o Buffer, off, seq, width, heads, hd, half, pos int, posDiv float32) error
	// RoPEPair rotates the q band (headsQ heads at offQ) AND the k band (headsK at offK) of
	// a fused QKV Buffer in ONE dispatch (§T613), rows `stride` floats wide, in place.
	RoPEPair(qkv, inv Buffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, pos int, posDiv float32) error
	Blit(src Buffer, srcOff int, dst Buffer, dstOff, n int) error
	// Copy2D moves a strided rows×rowFloats sub-matrix (the fused-QKV band extraction, §T613):
	// row r copies from src[srcOff+r·srcStride:] to dst[dstOff+r·dstStride:].
	Copy2D(src Buffer, srcOff, srcStride int, dst Buffer, dstOff, dstStride, rows, rowFloats int) error
	MHA(q, k, v, o Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error
	// Unary applies a supported Unary selector elementwise from x to o.
	Unary(x, o Buffer, op int) error
	// Binary applies a supported Binary selector elementwise to a and b.
	Binary(a, b, o Buffer, op int) error
	QMatMulResident(x Buffer, w Weight, o Buffer, m int) error
	// Commit submits without waiting; Wait blocks until done (§T614 encode-overlap split).
	// Backends without async submit implement Commit as a deferral and Wait as Finish.
	Commit() error
	Wait() error
	Finish() error
	Free()
}
