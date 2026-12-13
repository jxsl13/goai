//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/inkling_stages.metal
var inklingStagesSource string

func init() {
	C.mtl_set_inkling_stages_source((*C.char)(unsafe.Pointer(unsafe.StringData(inklingStagesSource))), C.size_t(len(inklingStagesSource)))
}

const (
	inklingDepthMix = iota
	inklingHeadTransform
	inklingConvolution
	inklingControl
	inklingLogitCap
)

type inklingStageShape struct {
	width, count, rows, position, heads int
	clip, epsilon, scale                float32
}

func (m decodeRecorder) inklingStage(kind int, buffers [5]gpudecode.Buffer, lengths [5]int, p inklingStageShape) error {
	if m.r == nil || m.r.handle == nil || p.width < 1 || p.width > math.MaxInt32 ||
		p.rows < 1 || p.rows > math.MaxInt32 || p.position < 0 || p.position > math.MaxInt32 {
		return fmt.Errorf("metal: invalid Inkling stage geometry")
	}
	var handles [5]unsafe.Pointer
	for i, buffer := range buffers {
		if lengths[i] == 0 {
			continue
		}
		b, ok := buffer.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < lengths[i] {
			return fmt.Errorf("metal: invalid Inkling stage buffer %d", i)
		}
		handles[i] = b.handle
	}
	rc := C.mtl_recorder_inkling_stage(m.r.handle, C.int(kind), handles[0], handles[1], handles[2], handles[3], handles[4],
		C.int(p.width), C.int(p.count), C.int(p.rows), C.int(p.position), C.int(p.heads), C.float(p.clip), C.float(p.epsilon), C.float(p.scale), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: Inkling stage %d failed (%d)", kind, int(rc))
	}
	return nil
}

// InklingDepthMix applies each learned query to normalized prior blocks and
// the current residual, then writes the weighted normalized vectors.
func (m decodeRecorder) InklingDepthMix(current, bank, queries, out gpudecode.Buffer, width, blocks, rows int) error {
	if blocks < 0 || blocks > 512 || rows < 1 || rows > 4 || width < 1 || width > math.MaxInt32 {
		return fmt.Errorf("metal: invalid Inkling depth mix geometry")
	}
	return m.inklingStage(inklingDepthMix, [5]gpudecode.Buffer{current, bank, queries, out},
		[5]int{width, width * blocks, width * rows, width * rows}, inklingStageShape{width: width, count: blocks, rows: rows, epsilon: 1e-6})
}

// InklingHeadTransform applies per-head clipping or RMS normalization in place,
// with optional per-feature gains and a final position scale.
func (m decodeRecorder) InklingHeadTransform(values, gain gpudecode.Buffer, heads, width int, clip, eps, scale float32) error {
	if heads < 1 || heads > math.MaxInt32 || width < 1 || width > math.MaxInt32 ||
		!finiteSiTU(clip) || !finiteSiTU(eps) || !finiteSiTU(scale) || clip < 0 || eps < 0 || (clip == 0 && eps == 0) {
		return fmt.Errorf("metal: invalid Inkling head transform")
	}
	length, flag := 0, 0
	if gain != nil {
		length, flag = heads*width, 1
	}
	return m.inklingStage(inklingHeadTransform, [5]gpudecode.Buffer{values, gain}, [5]int{heads * width, length},
		inklingStageShape{width: width, count: flag, rows: heads, clip: clip, epsilon: eps, scale: scale})
}

// InklingConvolution filters one input row and retains the unfiltered row in
// its per-visit history. A nil dynamic buffer selects static taps alone.
func (m decodeRecorder) InklingConvolution(input, filters, dynamic, history, out gpudecode.Buffer, width, taps, heads, pos int) error {
	if width < 1 || width > math.MaxInt32 || taps < 2 || taps > 64 || pos < 0 || pos > math.MaxInt32 ||
		dynamic != nil && (heads < 1 || width%heads != 0) {
		return fmt.Errorf("metal: invalid Inkling convolution geometry")
	}
	factor := taps + 1
	if dynamic == nil {
		heads = 0
	} else {
		factor += taps
	}
	return m.inklingStage(inklingConvolution, [5]gpudecode.Buffer{input, filters, dynamic, history, out},
		[5]int{width, width * taps, heads * taps, width * (taps - 1), width},
		inklingStageShape{width: width, count: taps, rows: 1, position: pos, heads: heads, scale: float32(1 / math.Sqrt(float64(factor)))})
}

// InklingControl combines a residual and a cross-pass message with the two
// projected controls. The residual is updated in place.
func (m decodeRecorder) InklingControl(current, message, gain, forget gpudecode.Buffer, width int) error {
	return m.inklingStage(inklingControl, [5]gpudecode.Buffer{current, message, gain, forget}, [5]int{width, width, width, width},
		inklingStageShape{width: width, rows: 1})
}

// InklingLogitCap applies cap*tanh(logits/cap) in place before readback.
func (m decodeRecorder) InklingLogitCap(logits gpudecode.Buffer, width int, cap float32) error {
	if !(cap > 0) || cap > math.MaxFloat32 {
		return fmt.Errorf("metal: invalid Inkling logit cap")
	}
	return m.inklingStage(inklingLogitCap, [5]gpudecode.Buffer{logits}, [5]int{width},
		inklingStageShape{width: width, rows: 1, clip: cap})
}
