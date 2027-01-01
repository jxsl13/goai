//go:build cgo && goexperiment.simd

package cpuq8k

import (
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// FuseSwiGLUStrictBatch uses the single-row CPU activation on a batch of
// private gate and up projections. Complete SIMD groups cannot straddle
// row boundaries. Decline views that would expose extra storage to the
// in-place kernel, which operates on the full backing slices.
func (p groupedProvider) FuseSwiGLUStrictBatch(gate, up *tensor.Tensor) bool {
	if gate == nil || up == nil || gate.Ndim() != 2 || !gate.Shape().Equal(up.Shape()) ||
		gate.Dtype() != tensor.F32 || up.Dtype() != tensor.F32 ||
		gate.Device().Kind() != tensor.KindCPU || up.Device().Kind() != tensor.KindCPU {
		return false
	}
	rows, width := gate.Shape()[0], gate.Shape()[1]
	if rows < 2 || rows > shortI8MMPrefillRows || width <= 0 || width%4 != 0 ||
		len(gate.Storage().F32()) != gate.Numel() || len(up.Storage().F32()) != up.Numel() {
		return false
	}
	return p.FuseSwiGLUInPlace(gate, up) && simd.AllFiniteF32(gate.Storage().F32())
}
