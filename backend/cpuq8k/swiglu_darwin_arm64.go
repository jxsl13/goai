//go:build cgo && !goexperiment.simd

package cpuq8k

/*
#cgo noescape q8k_swiglu64
#cgo nocallback q8k_swiglu64
#include <stddef.h>
int q8k_swiglu64(float *gate, const float *up, size_t n);
*/
import "C"

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func fuseSwiGLUBatch(gate, up *tensor.Tensor) bool {
	const chunk = 4096
	if gate == nil || up == nil || gate.Ndim() != 2 || gate.Shape()[0] < 2 ||
		gate.Dtype() != tensor.F32 || up.Dtype() != tensor.F32 || !gate.Shape().Equal(up.Shape()) ||
		!gate.IsContiguous() || !up.IsContiguous() || gate.Offset() != 0 || up.Offset() != 0 || gate.Storage() == up.Storage() {
		return false
	}
	g, u := gate.Storage().F32(), up.Storage().F32()
	n := len(g)
	if n < 2*chunk || n%4 != 0 || n != gate.Numel() || len(u) != n {
		return false
	}
	parallel.Rows(1+(n-1)/chunk, func(lo, hi int) {
		start, end := lo*chunk, min(hi*chunk, n)
		fuseSwiGLURange(g[start:end], u[start:end])
	})
	return true
}

// The native range is always nonempty and aligned to four elements. Outliers
// fall back to the same scalar SiLU and F32 multiply used by the CPU backend.
func fuseSwiGLURange(gate, up []float32) {
	if C.q8k_swiglu64((*C.float)(unsafe.Pointer(&gate[0])), (*C.float)(unsafe.Pointer(&up[0])), C.size_t(len(gate))) != 0 {
		return
	}
	for i, v := range gate {
		x := float64(v)
		gate[i] = float32(x / (1 + math.Exp(-x)))
	}
	simd.MulF32(gate, gate, up)
}
