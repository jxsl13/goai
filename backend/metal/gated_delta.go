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
	"slices"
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

// GatedDeltaPreparation128 describes device buffers for a chunk of 128-wide
// gated delta attention. QKV holds token-major query, key and value bands.
// QKVStride is the row width in floats, including any unused trailing bands.
// It must be a multiple of four.
// BetaAlpha holds the beta logits followed by alpha logits for each token.
// Filters are tap-major, ordered from oldest to newest. History holds the
// preceding Taps-1 QKV rows in chronological order, without trailing bands.
// Zero-pad any missing prefix rows. History may be nil for a single tap.
// TimeBias and Rate hold one float per value head. The decay is
// exp(Rate * softplus(alpha + TimeBias)) and Beta is sigmoid(betaLogit).
// Query, Key, Value, Decay and Beta use the layouts of [Recorder.GatedDelta128].
type GatedDeltaPreparation128 struct {
	QKV, BetaAlpha, Filters, History, TimeBias, Rate *DeviceBuffer
	Query, Key, Value, Decay, Beta                   *DeviceBuffer
	Tokens, KeyHeads, ValueHeads, Taps, QKVStride    int
}

// PrepareGatedDelta128 records causal depthwise convolution with SiLU,
// query/key normalization with epsilon 1e-6 and gate activation. It folds 1/sqrt(128) into
// Query. The input buffers, including History, are read-only so the caller
// can commit a prefix after verification. Outputs must be distinct from
// all other buffers. On a concurrent recorder, use Barrier before consuming
// the prepared outputs.
func (r *Recorder) PrepareGatedDelta128(p GatedDeltaPreparation128) error {
	return r.prepareGatedDelta128(p, nil, nil, 0, 0)
}

// A dispatch uses contiguous rows, independent decode slots, or prompt
// spans (start, length, slot, prior position). Zero slots signals an invalid
// grid. Metal accepts at most 4 KiB of inline indices per dispatch.
func gatedDeltaGrid(states []uint32, spans [][4]uint32, rows int) (slots, height int, indices *uint32) {
	var seen [512]bool
	if spans != nil {
		if len(spans) == 0 || len(spans) > 256 || len(states) != 0 || rows < 1 {
			return 0, 0, nil
		}
		end := 0
		for _, span := range spans {
			begin, n, id := int(span[0]), int(span[1]), int(span[2])
			if begin < end || n == 0 || begin > rows-n || id >= len(seen) || seen[id] {
				return 0, 0, nil
			}
			seen[id] = true
			end = begin + n
			height = max(height, n)
			slots = max(slots, id+1)
		}
		return slots, height, &spans[0][0]
	}
	if len(states) == 0 {
		return 1, rows, nil
	}
	if rows < 1 || rows > len(seen) || len(states) != 2*rows {
		return 0, 0, nil
	}
	for i := range rows {
		slot := states[2*i]
		if slot >= uint32(len(seen)) || seen[slot] {
			return 0, 0, nil
		}
		seen[slot] = true
		slots = max(slots, int(slot)+1)
	}
	return slots, rows, &states[0]
}

func (r *Recorder) prepareGatedDelta128(p GatedDeltaPreparation128, states []uint32, spans [][4]uint32, slot, start int) error {
	const width = 128
	slots, height, indices := gatedDeltaGrid(states, spans, p.Tokens)
	if len(spans) > 0 && (slot != 0 || start != 0) {
		return errors.New("metal: invalid gated delta preparation offsets")
	}
	if r == nil || r.handle == nil || slots == 0 || slot < 0 || slot >= 512 || p.Tokens < 1 || start < 0 || start > math.MaxInt32-p.Tokens || p.Taps < 1 || p.KeyHeads < 1 ||
		p.ValueHeads < p.KeyHeads || p.ValueHeads%p.KeyHeads != 0 || p.ValueHeads > math.MaxInt32/(width*width) {
		return errors.New("metal: invalid gated delta preparation dimensions")
	}
	channels := (2*p.KeyHeads + p.ValueHeads) * width
	if p.QKVStride < channels || p.QKVStride%4 != 0 || start+p.Tokens > math.MaxInt32/p.QKVStride ||
		p.Taps > math.MaxInt32/channels || (p.Taps-1) > math.MaxInt32/channels/(slots+slot) {
		return errors.New("metal: gated delta preparation exceeds buffer indexing or has an invalid stride")
	}
	end := start + p.Tokens
	query := end * p.KeyHeads * width
	gates := end * p.ValueHeads
	const inputCount = 6
	buffers := [...]*DeviceBuffer{p.QKV, p.BetaAlpha, p.Filters, p.History, p.TimeBias, p.Rate, p.Query, p.Key, p.Value, p.Decay, p.Beta}
	sizes := [...]int{end * p.QKVStride, 2 * gates, p.Taps * channels, (p.Taps - 1) * channels * (slots + slot),
		p.ValueHeads, p.ValueHeads, query, query, gates * width, gates, gates}
	var handles [len(buffers)]unsafe.Pointer
	for i, b := range buffers {
		if sizes[i] == 0 {
			handles[i] = handles[0] // no history reads when there is one tap
			continue
		}
		if b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] {
			return errors.New("metal: gated delta preparation requires live float32 buffers of sufficient size")
		}
		if i >= inputCount && slices.Contains(handles[:i], b.handle) {
			return errors.New("metal: aliased gated delta preparation output")
		}
		handles[i] = b.handle
	}
	rc := C.mtl_recorder_gated_delta_prepare(r.handle,
		(*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource)), &handles[0],
		C.int(start), C.int(height), C.int(p.KeyHeads), C.int(p.ValueHeads), C.int(p.Taps), C.int(p.QKVStride), C.size_t(slot*(p.Taps-1)*channels*4), (*C.uint32_t)(unsafe.Pointer(indices)), C.int(len(spans)), boolToCInt(r.pendingBarrier))
	runtime.KeepAlive(p)
	if rc != 0 {
		return fmt.Errorf("metal: recording gated delta preparation failed (%d)", int(rc))
	}
	r.pendingBarrier = false
	return nil
}

// Span entries are (start row, row count, slot, prior position). Each
// slot must have a single writer across the entire command.
func (r *Recorder) gatedDeltaHistory(x, h *DeviceBuffer, keep, width, stride int, spans [][4]uint32) error {
	if r == nil || r.handle == nil || x == nil || h == nil || x.handle == nil || h.handle == nil || x.handle == h.handle ||
		x.bytes != 4 || h.bytes != 4 || keep < 1 || width < 4 || width%4 != 0 || stride < width || stride%4 != 0 || len(spans) == 0 || len(spans) > 512 {
		return errors.New("metal: invalid gated delta history buffers or shape")
	}
	var seen [512]bool
	for _, span := range spans {
		start, rows, slot := int(span[0]), int(span[1]), int(span[2])
		if rows == 0 || start > x.n/stride-rows || slot >= len(seen) || seen[slot] || slot >= h.n/width/keep {
			return errors.New("metal: invalid gated delta history span")
		}
		seen[slot] = true
	}
	rc := C.mtl_recorder_gated_delta_history(r.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource)),
		x.handle, h.handle, (*C.uint32_t)(unsafe.Pointer(&spans[0][0])), C.int(len(spans)), C.int(keep), C.int(width), C.int(stride), boolToCInt(r.pendingBarrier))
	runtime.KeepAlive(x)
	runtime.KeepAlive(h)
	if rc != 0 {
		return fmt.Errorf("metal: recording gated delta history failed (%d)", int(rc))
	}
	r.pendingBarrier = false
	return nil
}

// GatedDeltaOutput128 applies per-head RMS normalization and sigmoid gating
// to a recorded gated delta output. Input and out have shape [tokens,heads,128].
// The same 128 gain values are used for each head. Gate logits start at
// gateOffset floats in each row of gateStride floats. Input and out may be the
// same buffer. Out must be distinct from gate and gain. On a concurrent
// recorder, use Barrier between dependent dispatches.
func (r *Recorder) GatedDeltaOutput128(input, gate, gain, out *DeviceBuffer, tokens, heads, gateStride, gateOffset int, eps float32) error {
	return r.recordGatedDeltaOutput128(input, gate, gain, out, tokens, heads, gateStride, gateOffset, eps, false)
}

// GatedDeltaOutputSiLU128 is [Recorder.GatedDeltaOutput128] with SiLU gating,
// gate·sigmoid(gate), the Qwen3.5 output gate.
func (r *Recorder) GatedDeltaOutputSiLU128(input, gate, gain, out *DeviceBuffer, tokens, heads, gateStride, gateOffset int, eps float32) error {
	return r.recordGatedDeltaOutput128(input, gate, gain, out, tokens, heads, gateStride, gateOffset, eps, true)
}

func (r *Recorder) recordGatedDeltaOutput128(input, gate, gain, out *DeviceBuffer, tokens, heads, gateStride, gateOffset int, eps float32, silu bool) error {
	const width = 128
	if r == nil || r.handle == nil || tokens < 1 || heads < 1 || heads > math.MaxInt32/width ||
		!(eps > 0) || math.IsInf(float64(eps), 0) {
		return errors.New("metal: invalid gated delta output dimensions or epsilon")
	}
	row := heads * width
	if gateStride < row || gateOffset < 0 || gateOffset > gateStride-row || tokens > math.MaxInt32/gateStride {
		return errors.New("metal: invalid gated delta output gate band")
	}
	buffers := [...]*DeviceBuffer{input, gate, gain, out}
	sizes := [...]int{tokens * row, (tokens-1)*gateStride + gateOffset + row, width, tokens * row}
	for i, b := range buffers {
		if b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] {
			return errors.New("metal: gated delta output requires live float32 buffers of sufficient size")
		}
	}
	if out.handle == gate.handle || out.handle == gain.handle {
		return errors.New("metal: aliased gated delta output")
	}
	rc := C.mtl_recorder_gated_delta_output(r.handle,
		(*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource)),
		input.handle, gate.handle, gain.handle, out.handle,
		C.int(tokens), C.int(heads), C.int(gateStride), C.int(gateOffset), C.float(eps), boolToCInt(silu), boolToCInt(r.pendingBarrier))
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: recording gated delta output failed (%d)", int(rc))
	}
	r.pendingBarrier = false
	return nil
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
	return r.recordGatedDelta128(q, k, v, decay, beta, state, nil, state, out, start, tokens, keyHeads, valueHeads, nil, nil, 0, false)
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
	return r.recordGatedDelta128(q, k, v, decay, beta, parent, first, next, out, start, 2, keyHeads, valueHeads, nil, nil, 0, false)
}

// A nil next leaves the state unchanged. Only spans support it.
func (r *Recorder) recordGatedDelta128(q, k, v, decay, beta, parent, first, next, out *DeviceBuffer, start, tokens, keyHeads, valueHeads int, states []uint32, spans [][4]uint32, slot int, reset bool) error {
	slots, _, indices := gatedDeltaGrid(states, spans, tokens)
	if len(spans) > 0 && (slot != 0 || start != 0 || first != nil) || len(spans) == 0 && next == nil {
		return errors.New("metal: invalid gated delta prompt batch")
	}
	if r == nil || r.handle == nil || slots == 0 || slot < 0 || slot >= 512 || start < 0 || tokens <= 0 || start > math.MaxInt32-tokens ||
		keyHeads <= 0 || valueHeads < keyHeads || valueHeads%keyHeads != 0 || valueHeads > math.MaxInt32/(128*128)/(slots+slot) {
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
		!parent.validGatedDeltaState(valueHeads*(slots+slot)) || next != nil && !next.validGatedDeltaState(valueHeads*(slots+slot)) || !fits(out, gates*128) {
		return errors.New("metal: gated delta requires live float32 buffers of sufficient size")
	}
	var nextHandle unsafe.Pointer
	if next != nil {
		nextHandle = next.handle
	}
	if parent.handle == out.handle || nextHandle == out.handle {
		return errors.New("metal: aliased gated delta state and output")
	}
	var firstHandle unsafe.Pointer
	if first != nil {
		if !first.validGatedDeltaState(valueHeads) || first.handle == parent.handle || first.handle == nextHandle ||
			nextHandle == parent.handle || first.handle == out.handle {
			return errors.New("metal: gated delta pair requires distinct live float32 states and output")
		}
		firstHandle = first.handle
	}
	for _, b := range [...]*DeviceBuffer{q, k, v, decay, beta} {
		if b.handle == out.handle || b.handle == parent.handle || b.handle == firstHandle || b.handle == nextHandle {
			return errors.New("metal: aliased gated delta output or state")
		}
	}
	rc := C.mtl_recorder_gated_delta(r.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(gatedDeltaSource))), C.size_t(len(gatedDeltaSource)),
		q.handle, k.handle, v.handle, decay.handle, beta.handle, parent.handle, firstHandle, nextHandle, out.handle,
		C.int(start), C.int(tokens), C.int(keyHeads), C.int(valueHeads), C.size_t(slot*valueHeads*128*128*4), (*C.uint32_t)(unsafe.Pointer(indices)), C.int(len(spans)), boolToCInt(reset), boolToCInt(r.pendingBarrier))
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
