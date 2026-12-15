package spatialpad

import (
	"math"

	"github.com/jxsl13/goai/backend"
)

// resizeAxis packs the CPU's coordinate plan into one four-word GPU
// entry per output coordinate: two indices followed by two FP32 weights.
func resizeAxis(in, out int, mode backend.UpsampleMode) ([]uint32, error) {
	taps, err := UpsampleTaps(in, out, mode)
	if err != nil {
		return nil, err
	}
	packed := make([]uint32, 4*len(taps))
	for i, t := range taps {
		j := i * 4
		packed[j], packed[j+1] = uint32(t[0].Index), uint32(t[1].Index)
		packed[j+2], packed[j+3] = math.Float32bits(float32(t[0].Weight)), math.Float32bits(float32(t[1].Weight))
	}
	return packed, nil
}

// ResizePlan supplies the native kernels with the axis buffers and sampling mode.
type ResizePlan struct {
	Rows, Cols []uint32
	Mode       int
}

var unusedresizeAxis = [4]uint32{}

// PlanResize prepares the taps. Exact 2× nearest uses one invocation per input,
// so it needs no coordinate table. The unused descriptors still have storage.
func PlanResize(h, w int, a backend.UpsampleAttrs) (ResizePlan, error) {
	if doubleNearest(h, w, a) {
		return ResizePlan{unusedresizeAxis[:], unusedresizeAxis[:], 2}, nil
	}
	rows, err := resizeAxis(h, a.OutH, a.Mode)
	if err != nil {
		return ResizePlan{}, err
	}
	cols, err := resizeAxis(w, a.OutW, a.Mode)
	if err != nil {
		return ResizePlan{}, err
	}
	var mode int
	if a.Mode == backend.UpsampleNearest {
		mode = 1
	}
	return ResizePlan{rows, cols, mode}, nil
}
