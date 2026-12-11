//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/tensor"
)

//go:embed kernels/gated_delta.metal
var gatedDeltaSource string

// GatedDeltaNet128F32 normalizes queries and keys and evaluates one 128-wide
// head with activated decay and beta gates. It returns used=false for unsupported shapes or devices.
// GatedDeltaNet uses it for unrecorded Metal inference.
func (Backend) GatedDeltaNet128F32(q, k, v, decay, beta *tensor.Tensor) (*tensor.Tensor, bool, error) {
	if q == nil || q.Ndim() != 2 || q.Shape()[1] != 128 || !Available() {
		return nil, false, nil
	}
	tokens := q.Shape()[0]
	if tokens < 1 || tokens > math.MaxInt32/(128*4) {
		return nil, false, nil
	}
	inputs := [...]*tensor.Tensor{q, k, v, decay, beta}
	for i, t := range inputs {
		width := 128
		if i >= 3 {
			width = 1
		}
		if t == nil || t.Dtype() != tensor.F32 || t.Ndim() != 2 || t.Shape()[0] != tokens || t.Shape()[1] != width || !t.IsContiguous() {
			return nil, false, nil
		}
	}
	if C.mtl_gated_delta_available((*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource))) == 0 {
		return nil, false, nil
	}
	var buffers [5]*DeviceBuffer
	for i, t := range inputs {
		data := t.Storage().F32()[t.Offset() : t.Offset()+t.Numel()]
		if i < 2 {
			// Normalize once before uploading. The resident recorder entry also
			// accepts vectors normalized on device by a preceding model layer.
			normalized := make([]float32, len(data))
			for start := 0; start < len(data); start += 128 {
				row := data[start : start+128]
				var sum float64
				for _, x := range row {
					sum += float64(x * x)
				}
				norm := float32(math.Sqrt(float64(float32(sum) + 1e-12)))
				for j, x := range row {
					normalized[start+j] = x / norm
				}
			}
			data = normalized
		}
		b, err := NewDeviceBufferF32(data)
		if err != nil {
			return nil, true, err
		}
		defer b.Release()
		buffers[i] = b
	}
	state, err := newZeroDeviceBuffer(128*128, 4)
	if err != nil {
		return nil, true, err
	}
	defer state.Release()
	out := tensor.NewOn(device{}, tensor.F32, q.Shape())
	result, err := newZeroDeviceBuffer(out.Numel(), 4)
	if err != nil {
		return nil, true, err
	}
	defer result.Release()
	r, err := NewRecorder()
	if err != nil {
		return nil, true, err
	}
	defer r.Free()
	if err := r.GatedDelta128(buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], state, result, 0, tokens, 1, 1); err != nil {
		return nil, true, err
	}
	if err := r.Finish(); err != nil {
		return nil, true, err
	}
	if err := result.DownloadF32(out.Storage().F32()); err != nil {
		return nil, true, err
	}
	return out, true, nil
}

// GatedDelta128 records a chunk of gated delta attention over one sequence.
// Query and key are [tokens,keyHeads,128], value and out are [tokens,valueHeads,128],
// and the activated decay and beta gates are [tokens,valueHeads]. Value head h
// uses key head h % keyHeads. The caller supplies normalized query/key vectors
// with any readout scale folded into query. The [valueHeads,128,128] state is
// updated in place. Start selects the first token in every input and output
// buffer. A zero state begins a sequence. State and out must not alias each
// other or any input. On a concurrent recorder, use Barrier between dependent
// dispatches.
func (r *Recorder) GatedDelta128(q, k, v, decay, beta, state, out *DeviceBuffer, start, tokens, keyHeads, valueHeads int) error {
	return r.recordGatedDelta128(q, k, v, decay, beta, state, nil, state, out, start, tokens, keyHeads, valueHeads)
}

// GatedDeltaPair128 evaluates two consecutive tokens in one recorded dispatch.
// It retains parent and writes the state after one token to first and after
// both tokens to next. The caller can select either state after verification.
// The state buffers must be distinct. Token layout, start, normalization and
// recorder barriers follow [Recorder.GatedDelta128].
func (r *Recorder) GatedDeltaPair128(q, k, v, decay, beta, parent, first, next, out *DeviceBuffer, start, keyHeads, valueHeads int) error {
	if first == nil {
		return errors.New("metal: gated delta pair requires a first state buffer")
	}
	return r.recordGatedDelta128(q, k, v, decay, beta, parent, first, next, out, start, 2, keyHeads, valueHeads)
}

func (r *Recorder) recordGatedDelta128(q, k, v, decay, beta, parent, first, next, out *DeviceBuffer, start, tokens, keyHeads, valueHeads int) error {
	if r == nil || r.handle == nil || start < 0 || tokens <= 0 || start > math.MaxInt32-tokens ||
		keyHeads <= 0 || valueHeads < keyHeads || valueHeads%keyHeads != 0 || valueHeads > math.MaxInt32/(128*128) {
		return errors.New("metal: invalid gated delta recorder or dimensions")
	}
	end := start + tokens
	if end > math.MaxInt32/(valueHeads*128) {
		return errors.New("metal: gated delta token range exceeds buffer indexing")
	}
	gates := end * valueHeads
	keys := end * keyHeads * 128
	fits := func(b *DeviceBuffer, n int) bool {
		return b != nil && b.handle != nil && b.bytes == 4 && b.n >= n
	}
	if !fits(q, keys) || !fits(k, keys) || !fits(v, gates*128) || !fits(decay, gates) || !fits(beta, gates) ||
		!parent.validGatedDeltaState(valueHeads) || !next.validGatedDeltaState(valueHeads) || !fits(out, gates*128) {
		return errors.New("metal: gated delta requires live float32 buffers of sufficient size")
	}
	if parent.handle == out.handle || next.handle == out.handle {
		return errors.New("metal: aliased gated delta state and output")
	}
	var firstHandle unsafe.Pointer
	if first != nil {
		if !first.validGatedDeltaState(valueHeads) || first.handle == parent.handle || first.handle == next.handle ||
			next.handle == parent.handle || first.handle == out.handle {
			return errors.New("metal: gated delta pair requires distinct live float32 states and output")
		}
		firstHandle = first.handle
	}
	for _, b := range [...]*DeviceBuffer{q, k, v, decay, beta} {
		if b.handle == out.handle || b.handle == parent.handle || b.handle == firstHandle || b.handle == next.handle {
			return errors.New("metal: aliased gated delta output or state")
		}
	}
	rc := C.mtl_recorder_gated_delta(r.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource)),
		q.handle, k.handle, v.handle, decay.handle, beta.handle, parent.handle, firstHandle, next.handle, out.handle,
		C.int(start), C.int(tokens), C.int(keyHeads), C.int(valueHeads), boolToCInt(r.pendingBarrier))
	runtime.KeepAlive(q)
	runtime.KeepAlive(k)
	runtime.KeepAlive(v)
	runtime.KeepAlive(decay)
	runtime.KeepAlive(beta)
	runtime.KeepAlive(parent)
	runtime.KeepAlive(first)
	runtime.KeepAlive(next)
	runtime.KeepAlive(out)
	if rc != 0 {
		return fmt.Errorf("metal: recording gated delta attention failed (%d)", int(rc))
	}
	r.pendingBarrier = false
	return nil
}

// StepGatedDelta128 updates this shared float32 state on the CPU for one token.
// Query and key contain normalized 128-wide heads, with any readout scale
// folded into query. Each value head has 128 values and one activated decay
// and beta. Head mapping and state layout match [Recorder.GatedDelta128].
// Finish outstanding GPU work on the state before calling this method. The
// caller must have exclusive access to the state and dst for the call, and
// dst must not overlap any input.
func (state *DeviceBuffer) StepGatedDelta128(dst, query, key, value, decay, beta []float32) error {
	return state.StepGatedDelta128Into(state, dst, query, key, value, decay, beta)
}

// StepGatedDelta128Into computes [DeviceBuffer.StepGatedDelta128] into next.
// With distinct state buffers the receiver is preserved, so a caller can keep
// either state after verifying a token. Passing the receiver as next updates
// it in place. Complete pending GPU work on both buffers before the call
// and give the caller exclusive write access to next and dst.
func (state *DeviceBuffer) StepGatedDelta128Into(next *DeviceBuffer, dst, query, key, value, decay, beta []float32) error {
	const width = 128
	heads, keyHeads := len(decay), len(key)/width
	if heads == 0 || heads > math.MaxInt32/(width*width) || keyHeads == 0 || heads%keyHeads != 0 ||
		len(key)%width != 0 || len(query) != len(key) || len(value) != heads*width || len(dst) != len(value) || len(beta) != heads {
		return errors.New("metal: invalid gated delta step dimensions")
	}
	if !state.validGatedDeltaState(heads) || !next.validGatedDeltaState(heads) {
		return errors.New("metal: gated delta step requires sufficient live float32 state")
	}
	// Spread independent heads over up to four workers with at least four heads per worker.
	groups := max(1, min(4, runtime.GOMAXPROCS(0), heads/4))
	C.mtl_host_gated_delta_step(state.handle, next.handle, (*C.float)(&query[0]), (*C.float)(&key[0]), (*C.float)(&value[0]), (*C.float)(&decay[0]), (*C.float)(&beta[0]), (*C.float)(&dst[0]), C.int(keyHeads), C.int(heads), C.int(groups))
	runtime.KeepAlive(next)
	runtime.KeepAlive(state)
	return nil
}

// StepGatedDeltaPair128 evaluates two consecutive tokens on the CPU. Input and
// output slices use token-major order and the head layout of [DeviceBuffer.StepGatedDelta128].
// On return, state holds the state after the first token and next holds the
// state after both. Finish pending GPU work on both buffers before calling.
// The caller must own the two distinct buffers exclusively and dst must not
// overlap any input. workers bounds the number of concurrent head groups.
func (state *DeviceBuffer) StepGatedDeltaPair128(next *DeviceBuffer, dst, query, key, value, decay, beta []float32, workers int) error {
	const tokens = 2
	const width = 128
	heads := len(decay) / tokens
	keyHeads := len(key) / (tokens * width)
	if workers < 1 || heads == 0 || heads > math.MaxInt32/(width*width) ||
		len(decay) != tokens*heads || keyHeads == 0 || heads%keyHeads != 0 ||
		len(key) != tokens*keyHeads*width || len(query) != len(key) ||
		len(value) != tokens*heads*width || len(dst) != len(value) || len(beta) != len(decay) {
		return errors.New("metal: invalid gated delta pair dimensions or worker limit")
	}
	if !state.validGatedDeltaState(heads) || !next.validGatedDeltaState(heads) || state.handle == next.handle {
		return errors.New("metal: gated delta pair requires distinct live float32 states of sufficient size")
	}
	groups := min(workers, heads, runtime.GOMAXPROCS(0))
	C.mtl_host_gated_delta_pair(state.handle, next.handle,
		(*C.float)(&query[0]), (*C.float)(&key[0]), (*C.float)(&value[0]),
		(*C.float)(&decay[0]), (*C.float)(&beta[0]), (*C.float)(&dst[0]),
		C.int(keyHeads), C.int(heads), C.int(groups))
	runtime.KeepAlive(state)
	runtime.KeepAlive(next)
	return nil
}

func (state *DeviceBuffer) validGatedDeltaState(heads int) bool {
	const width = 128
	return state != nil && state.handle != nil && state.bytes == 4 && state.n >= heads*width*width
}
