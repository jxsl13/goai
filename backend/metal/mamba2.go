//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/mamba2.metal
var mamba2Source string

var initMamba2 = sync.OnceValue(func() error {
	if rc := C.mtl_init_mamba2((*C.char)(unsafe.Pointer(unsafe.StringData(mamba2Source))),
		C.size_t(len(mamba2Source))); rc != 0 {
		return fmt.Errorf("metal: initialize Mamba-2 kernels (%d)", int(rc))
	}
	return nil
})

func (m decodeRecorder) Mamba2Mix(b gpudecode.Mamba2Buffers, g gpudecode.Mamba2Geometry) error {
	return m.Mamba2MixCheckpoint(b, g, nil, 0, 0)
}

// Mamba2MixCheckpoint also packs the state and active convolution history
// after the first rows inputs at a float offset in snapshot. A nil snapshot
// with zero rows records the ordinary mixer.
func (m decodeRecorder) Mamba2MixCheckpoint(b gpudecode.Mamba2Buffers, g gpudecode.Mamba2Geometry, snapshot gpudecode.Buffer, offset, rows int) error {
	if m.r == nil || m.r.handle == nil || g.Rows < 1 || g.Heads < 1 ||
		g.HeadWidth < 8 || g.HeadWidth > 256 || g.HeadWidth%8 != 0 ||
		g.Heads > math.MaxInt32/128/g.HeadWidth || g.Groups < 1 || g.Heads%g.Groups != 0 ||
		g.Taps < 2 || !(g.Epsilon > 0) || g.Epsilon > math.MaxFloat32 {
		return fmt.Errorf("metal: invalid Mamba-2 geometry")
	}
	inner := g.Heads * g.HeadWidth
	conv := inner + 256*g.Groups
	projected := inner + conv + g.Heads
	if g.Rows > math.MaxInt32/projected || g.Taps > math.MaxInt32/conv {
		return fmt.Errorf("metal: Mamba-2 chunk exceeds Metal indexing limits")
	}
	inputs := [...]gpudecode.Buffer{b.Projected, b.Filter, b.Bias, b.History, b.NextHistory,
		b.Decay, b.Skip, b.DeltaBias, b.Gain, b.State, b.Output}
	lengths := [...]int{g.Rows * projected, g.Taps * conv, conv, (g.Taps - 1) * conv, (g.Taps - 1) * conv,
		g.Heads, g.Heads, g.Heads, inner, 128 * inner, g.Rows * inner}
	var buffers [len(inputs)]*DeviceBuffer
	for i, input := range inputs {
		value, ok := input.(*DeviceBuffer)
		if !ok || value == nil || value.handle == nil || value.bytes != 4 || value.n < lengths[i] {
			return fmt.Errorf("metal: invalid Mamba-2 buffer %d", i)
		}
		buffers[i] = value
	}
	if buffers[3].handle == buffers[4].handle || buffers[0].handle == buffers[10].handle {
		return fmt.Errorf("metal: Mamba-2 input and output buffers overlap")
	}
	var saved unsafe.Pointer
	if snapshot != nil {
		dst, ok := snapshot.(*DeviceBuffer)
		size := 128*inner + (g.Taps-1)*conv
		if !ok || dst == nil || dst.handle == nil || dst.bytes != 4 || offset < 0 || offset > dst.n-size || rows < 1 || rows > g.Rows {
			return fmt.Errorf("metal: invalid Mamba-2 checkpoint")
		}
		for _, input := range buffers {
			if input.handle == dst.handle {
				return fmt.Errorf("metal: overlapping Mamba-2 checkpoint")
			}
		}
		saved = dst.handle
	} else if rows != 0 || offset != 0 {
		return fmt.Errorf("metal: missing Mamba-2 checkpoint")
	}
	if err := initMamba2(); err != nil {
		return err
	}
	rc := C.mtl_recorder_mamba2_mix(m.r.handle, buffers[0].handle, buffers[1].handle, buffers[2].handle,
		buffers[3].handle, buffers[4].handle, buffers[5].handle, buffers[6].handle, buffers[7].handle,
		buffers[8].handle, buffers[9].handle, buffers[10].handle, C.int(g.Rows), C.int(g.Heads),
		C.int(g.HeadWidth), C.int(g.Groups), C.int(g.Taps), C.float(g.Epsilon), boolToCInt(g.Reset), m.r.takeBarrier(), saved, C.size_t(offset)*4, C.int(rows))
	runtime.KeepAlive(snapshot)
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: Mamba-2 mix failed (%d)", int(rc))
	}
	return nil
}
