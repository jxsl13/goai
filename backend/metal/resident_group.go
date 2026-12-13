//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// SupportsResidentQuantGroupRows reports the activation rows supported by grouped Metal projections.
func (Backend) SupportsResidentQuantGroupRows(rows int) bool {
	return rows > 0 && rows <= 64
}

// QMatMulResidentGroup submits independent quantized projections sharing the same activation.
func (b Backend) QMatMulResidentGroup(x *tensor.Tensor, weights []backend.ResidentWeight) ([3]*tensor.Tensor, bool, error) {
	var out [3]*tensor.Tensor
	if x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 || len(weights) < 2 || len(weights) > len(out) {
		return out, false, nil
	}
	m, k := x.Shape()[0], x.Shape()[1]
	if !b.SupportsResidentQuantGroupRows(m) || k <= 0 || k > math.MaxInt32 {
		return out, false, nil
	}
	var params [3]C.mtl_projection
	total := 0
	for i, w := range weights {
		p, ok := w.(*ResidentQWeight)
		if !ok || p == nil || p.handle == nil || !p.mapped || p.k != k ||
			p.n <= 0 || p.n > (math.MaxInt32/4-total)/m {
			return out, false, nil
		}
		switch p.qt {
		case qtQ4_K, qtQ6_K, qtQ8_0:
		default:
			return out, false, nil
		}
		params[i] = C.mtl_projection{weight: p.handle, offset: p.offset, rows: C.int(p.n), qtype: C.int(p.qt)}
		total += m * p.n
	}
	dst := make([]float32, total)
	x = x.Contiguous()
	rc := C.mtl_qmatmul_resident_group(
		(*C.float)(&x.Storage().F32()[x.Offset()]), (*C.float)(&dst[0]),
		C.int(m), C.int(k), &params[0], C.int(len(weights)),
	)
	runtime.KeepAlive(weights)
	if rc != 0 {
		return out, true, fmt.Errorf("metal: grouped projections failed (%d)", int(rc))
	}
	for i, p := range params[:len(weights)] {
		n := int(p.rows)
		out[i] = tensor.WrapFloat32(tensor.Shape{m, n}, dst[:m*n:m*n])
		dst = dst[m*n:]
	}
	return out, true, nil
}
