//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// GroupedRMSNorm normalizes equal-width groups independently and applies the
// corresponding slice of the full-width gain to each group.
func (m decodeRecorder) GroupedRMSNorm(x, gain, out gpudecode.Buffer, rows, dim, groups int, eps float32) error {
	if m.r == nil || m.r.handle == nil || rows < 1 || dim < 1 || groups < 1 || dim%groups != 0 ||
		rows > math.MaxInt32/dim || !(eps > 0) || eps > math.MaxFloat32 {
		return fmt.Errorf("metal: invalid grouped RMSNorm geometry")
	}
	var buffers [3]*DeviceBuffer
	for i, input := range [...]struct {
		b gpudecode.Buffer
		n int
	}{{x, rows * dim}, {gain, dim}, {out, rows * dim}} {
		b, ok := input.b.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < input.n {
			return fmt.Errorf("metal: invalid grouped RMSNorm buffer %d", i)
		}
		buffers[i] = b
	}
	rc := C.mtl_recorder_grouped_rmsnorm(m.r.handle, buffers[0].handle, buffers[1].handle,
		buffers[2].handle, C.int(rows), C.int(dim), C.int(groups), C.float(eps), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: grouped RMSNorm failed (%d)", int(rc))
	}
	return nil
}
