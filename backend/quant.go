package backend

import (
	"errors"

	"github.com/jxsl13/goai/tensor"
)

// ErrQuantUnsupported is returned by a QuantMatMuler for a ggml quant type it does not
// accelerate, signalling the caller to fall back to a CPU quantized matmul rather than treating
// it as a hard failure. Any OTHER error from QMatMul is a real fault and must propagate.
var ErrQuantUnsupported = errors.New("backend: quant type not accelerated")

// QuantMatMuler is an OPTIONAL capability a Backend may implement to run a quantized linear
// layer on its accelerator: y[M,N] = x[M,K] · dequant(weight)ᵀ with the weight kept in its
// ggml block-quantized byte form and dequantized IN-KERNEL, instead of materializing a
// full-precision weight matrix (§T142). quantType is the ggml type code (8=Q8_0, 12=Q4_K,
// 14=Q6_K, …); a backend returns ErrQuantUnsupported for a code it does not accelerate so
// callers fall back to the CPU path. This is a capability probe, not part of the core Backend
// interface — higher layers type-assert Default() to it (like Recorder), so a backend that
// lacks it, or lacks a given quant type, simply degrades to CPU with identical results.
type QuantMatMuler interface {
	QMatMul(x *tensor.Tensor, weight []byte, quantType uint32, n, k int) (*tensor.Tensor, error)
}

// ResidentWeight is a quantized weight uploaded ONCE to a device-resident accelerator buffer, run
// against many activations via QMatMul without re-uploading — the perf lever for the decode loop,
// which reuses every weight for every token (§T154). Close frees the device buffer.
type ResidentWeight interface {
	QMatMul(x *tensor.Tensor) (*tensor.Tensor, error)
	Close() error
}

// ResidentQuantMatMuler is an OPTIONAL capability (extends QuantMatMuler): a backend that can hold
// a quantized weight resident on the device. Higher layers (nn.QuantLinear) type-assert Default()
// to it and, when present, upload each weight once and reuse the handle. UploadQuant returns
// ErrQuantUnsupported for a quant type it does not accelerate resident, so the caller falls back
// to the per-call QuantMatMuler path.
type ResidentQuantMatMuler interface {
	UploadQuant(weight []byte, quantType uint32, n, k int) (ResidentWeight, error)
}

// ResidentQuantMatMulGrouper schedules two or three independent resident
// projections for the same input. Output order matches weights. Backends may
// advertise multi-row support through SupportsResidentQuantGroupRows(int) bool.
// The second result is false when the caller should run the projections separately.
type ResidentQuantMatMulGrouper interface {
	QMatMulResidentGroup(x *tensor.Tensor, weights []ResidentWeight) ([3]*tensor.Tensor, bool, error)
}

// ExpertToken identifies one input row and its normalized contribution from a routed expert.
type ExpertToken struct {
	Row    int     // Zero-based row of the input tensor.
	Weight float32 // Router weight applied when combining this expert's result.
}

// Q4KExpert contains the GGUF gate, up and down matrices for a SwiGLU expert.
type Q4KExpert struct {
	Gate   []byte        // Q4_K gate projection, [hidden, input].
	Up     []byte        // Q4_K up projection, [hidden, input].
	Down   []byte        // Q4_K down projection, [input, hidden].
	Tokens []ExpertToken // Selected rows in strictly increasing input order.
}

// RoutedQ4KSwiGLU is an optional inference capability. Experts are supplied in
// combination order. Each token occurs in exactly topK experts. A backend can
// decline an unsupported geometry by returning used=false and a nil error.
type RoutedQ4KSwiGLU interface {
	RoutedQ4KSwiGLU(x *tensor.Tensor, experts []Q4KExpert, hidden, topK int) (out *tensor.Tensor, used bool, err error)
}

// RoutedIQExperts evaluates selected clamped SwiGLU experts from mapped
// checkpoint banks. Each routes entry lists one expert's input rows.
// Add accumulates weighted contributions into dst in expert order.
// Calls may overlap on disjoint destinations. Close after the last call
// and before releasing the checkpoint.
type RoutedIQExperts interface {
	Add(dst, x []float32, routes [][]ExpertToken, limit float32) error
	Close() error
}
