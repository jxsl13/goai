//go:build vulkan && cgo

package vulkan

// #include "vk_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed shaders/gated_delta_prepare.spv
var gatedDeltaPrepareSpirv []byte

//go:embed shaders/gated_delta_gates.spv
var gatedDeltaGatesSpirv []byte

//go:embed shaders/gated_delta_state.spv
var gatedDeltaStateSpirv []byte

//go:embed shaders/gated_delta_output.spv
var gatedDeltaOutputSpirv []byte

//go:embed shaders/qk_head_norm.spv
var qkHeadNormSpirv []byte

const gatedDeltaWidth = 128

var gatedDeltaSupported bool

// SupportsGatedDelta128 reports whether the device can execute gated delta recurrence.
func (Backend) SupportsGatedDelta128() bool { return gatedDeltaSupported }

func gatedDeltaDims(tokens, keys, values int) bool {
	return tokens > 0 && tokens <= math.MaxUint16 && keys > 0 && values >= keys && values%keys == 0 &&
		values <= math.MaxUint16/8 && tokens <= math.MaxInt32/(values*gatedDeltaWidth) &&
		tokens*values <= 64*math.MaxUint16
}

func (v decodeRecorder) PrepareGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, value, decay, beta gpudecode.Buffer,
	tokens, keyHeads, valueHeads, taps, qkvStride int) error {
	if !gatedDeltaDims(tokens, keyHeads, valueHeads) || taps < 1 {
		return errors.New("vulkan: invalid gated delta preparation dimensions")
	}
	channels := (2*keyHeads + valueHeads) * gatedDeltaWidth
	if qkvStride < channels || qkvStride%4 != 0 || tokens > math.MaxInt32/qkvStride || taps > math.MaxInt32/channels {
		return errors.New("vulkan: invalid gated delta preparation stride or buffer range")
	}
	gates := tokens * valueHeads
	query := tokens * keyHeads * gatedDeltaWidth
	buffers := [...]gpudecode.Buffer{qkv, betaAlpha, filters, history, timeBias, rate, q, k, value, decay, beta}
	sizes := [...]int{tokens * qkvStride, 2 * gates, taps * channels, (taps - 1) * channels,
		valueHeads, valueHeads, query, query, gates * gatedDeltaWidth, gates, gates}
	var handles [len(buffers)]unsafe.Pointer
	for i, b := range buffers {
		if sizes[i] == 0 {
			handles[i] = handles[0] // no history reads for a one-tap convolution
			continue
		}
		buf, ok := b.(*DeviceBuffer)
		if !ok || buf == nil || buf.handle == nil || buf.n < sizes[i] {
			return errors.New("vulkan: gated delta preparation requires live float32 buffers of sufficient size")
		}
		if i >= 6 && slices.Contains(handles[:i], buf.handle) {
			return errors.New("vulkan: aliased gated delta preparation output")
		}
		handles[i] = buf.handle
	}
	rc := C.vk_recorder_gated_delta_prepare(v.r.handle,
		(*C.uint32_t)(unsafe.Pointer(&gatedDeltaPrepareSpirv[0])), C.int(len(gatedDeltaPrepareSpirv)),
		(*C.uint32_t)(unsafe.Pointer(&gatedDeltaGatesSpirv[0])), C.int(len(gatedDeltaGatesSpirv)),
		&handles[0], C.int(tokens), C.int(keyHeads), C.int(valueHeads), C.int(taps), C.int(qkvStride))
	if rc != 0 {
		return fmt.Errorf("vulkan: gated delta preparation failed (%d)", int(rc))
	}
	return nil
}

func (v decodeRecorder) GatedDelta128(q, k, value, decay, beta, state, out gpudecode.Buffer, tokens, keyHeads, valueHeads int) error {
	if !gatedDeltaSupported || !gatedDeltaDims(tokens, keyHeads, valueHeads) {
		return errors.New("vulkan: unsupported gated delta recurrence dimensions or subgroup")
	}
	query := tokens * keyHeads * gatedDeltaWidth
	gates := tokens * valueHeads
	buffers := [...]gpudecode.Buffer{q, k, value, decay, beta, state, out}
	sizes := [...]int{query, query, gates * gatedDeltaWidth, gates, gates, valueHeads * gatedDeltaWidth * gatedDeltaWidth, gates * gatedDeltaWidth}
	var handles [len(buffers)]unsafe.Pointer
	for i, b := range buffers {
		buf, ok := b.(*DeviceBuffer)
		if !ok || buf == nil || buf.handle == nil || buf.n < sizes[i] {
			return errors.New("vulkan: gated delta recurrence requires live float32 buffers of sufficient size")
		}
		if i >= 5 && slices.Contains(handles[:i], buf.handle) {
			return errors.New("vulkan: aliased gated delta recurrence state or output")
		}
		handles[i] = buf.handle
	}
	rc := C.vk_recorder_gated_delta(v.r.handle, (*C.uint32_t)(unsafe.Pointer(&gatedDeltaStateSpirv[0])), C.int(len(gatedDeltaStateSpirv)),
		&handles[0], C.int(tokens), C.int(keyHeads), C.int(valueHeads))
	if rc != 0 {
		return fmt.Errorf("vulkan: gated delta recurrence failed (%d)", int(rc))
	}
	return nil
}

func (v decodeRecorder) GatedDeltaOutputSiLU128(input, gate, gain, out gpudecode.Buffer, tokens, heads, stride, offset int, eps float32) error {
	return v.gatedDeltaOutput128(input, gate, gain, out, tokens, heads, stride, offset, eps, true)
}

func (v decodeRecorder) gatedDeltaOutput128(input, gate, gain, out gpudecode.Buffer, tokens, heads, stride, offset int, eps float32, silu bool) error {
	if tokens < 1 || tokens > math.MaxUint16 || heads < 1 || heads > math.MaxUint16 || !(eps > 0) || math.IsInf(float64(eps), 0) {
		return errors.New("vulkan: invalid gated delta output dimensions or epsilon")
	}
	width := heads * gatedDeltaWidth
	if stride < width || offset < 0 || offset > stride-width || tokens > math.MaxInt32/stride {
		return errors.New("vulkan: invalid gated delta output gate band")
	}
	buffers := [...]gpudecode.Buffer{input, gate, gain, out}
	sizes := [...]int{tokens * width, (tokens-1)*stride + offset + width, gatedDeltaWidth, tokens * width}
	var handles [len(buffers)]unsafe.Pointer
	for i, b := range buffers {
		buf, ok := b.(*DeviceBuffer)
		if !ok || buf == nil || buf.handle == nil || buf.n < sizes[i] {
			return errors.New("vulkan: gated delta output requires live float32 buffers of sufficient size")
		}
		handles[i] = buf.handle
	}
	if handles[3] == handles[1] || handles[3] == handles[2] {
		return errors.New("vulkan: aliased gated delta output")
	}
	siluFlag := C.int(0)
	if silu {
		siluFlag = 1
	}
	rc := C.vk_recorder_gated_delta_output(v.r.handle, (*C.uint32_t)(unsafe.Pointer(&gatedDeltaOutputSpirv[0])), C.int(len(gatedDeltaOutputSpirv)),
		handles[0], handles[1], handles[2], handles[3], C.int(tokens), C.int(heads), C.int(stride), C.int(offset), C.float(eps), siluFlag)
	if rc != 0 {
		return fmt.Errorf("vulkan: gated delta output failed (%d)", int(rc))
	}
	return nil
}

func (v decodeRecorder) QKHeadNorm(q, k, qGain, kGain gpudecode.Buffer, rows, qStride, kStride, kOffset, qHeads, kHeads, width int, qEps, kEps float32) error {
	if rows < 1 || rows > math.MaxUint16 || width < 1 || qHeads < 1 || kHeads < 1 ||
		qStride < width || kStride < width || kOffset < 0 || kOffset > kStride-width || qHeads > qStride/width ||
		kHeads > (kStride-kOffset)/width || max(qStride, kStride) > math.MaxInt32/rows || qHeads > math.MaxUint16-kHeads ||
		!(qEps > 0) || !(kEps > 0) || math.IsInf(float64(qEps), 0) || math.IsInf(float64(kEps), 0) {
		return errors.New("vulkan: invalid QK head norm shape")
	}
	buffers := [...]gpudecode.Buffer{q, k, qGain, kGain}
	sizes := [...]int{rows * qStride, rows * kStride, width, width}
	var handles [len(buffers)]unsafe.Pointer
	for i, b := range buffers {
		buf, ok := b.(*DeviceBuffer)
		if !ok || buf == nil || buf.handle == nil || buf.n < sizes[i] {
			return errors.New("vulkan: QK head norm requires live float32 buffers of sufficient size")
		}
		handles[i] = buf.handle
	}
	if slices.Contains(handles[2:], handles[0]) || slices.Contains(handles[2:], handles[1]) ||
		(handles[0] == handles[1] && (qStride != kStride || kOffset < qHeads*width)) {
		return errors.New("vulkan: overlapping QK head norm bands or gain")
	}
	rc := C.vk_recorder_qk_head_norm(v.r.handle, (*C.uint32_t)(unsafe.Pointer(&qkHeadNormSpirv[0])), C.int(len(qkHeadNormSpirv)),
		handles[0], handles[1], handles[2], handles[3], C.int(rows), C.int(qStride), C.int(kStride), C.int(kOffset),
		C.int(qHeads), C.int(kHeads), C.int(width), C.float(qEps), C.float(kEps))
	if rc != 0 {
		return fmt.Errorf("vulkan: QK head norm failed (%d)", int(rc))
	}
	return nil
}
