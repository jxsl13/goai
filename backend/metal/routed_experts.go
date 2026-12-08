//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// RoutedQ4KSwiGLU evaluates routed expert projections together on Metal.
// Each expert's last tile is zero-padded. The input and result stay in token order.
func (Backend) RoutedQ4KSwiGLU(x *tensor.Tensor, experts []backend.Q4KExpert, hidden, topK int) (*tensor.Tensor, bool, error) {
	if x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 || topK < 1 || topK > len(experts) {
		return nil, false, nil
	}
	n, dim := x.Shape()[0], x.Shape()[1]
	if n < 64 || hidden <= 0 || dim <= 0 || hidden%256 != 0 || dim%256 != 0 ||
		dim > math.MaxInt32/hidden || n > math.MaxInt32/max(dim, topK) || !Available() {
		return nil, false, nil
	}
	// The encoding is 144 bytes per 256 weights. Both dimensions are
	// block aligned, so transposing the down projection preserves its size.
	bytesPerExpert := (dim * hidden / 256) * 144
	active, padded, selected := 0, 0, 0
	for _, e := range experts {
		if len(e.Tokens) == 0 {
			continue
		}
		active++
		if len(e.Gate) != bytesPerExpert || len(e.Up) != bytesPerExpert || len(e.Down) != bytesPerExpert || len(e.Tokens) > n {
			return nil, false, fmt.Errorf("metal: inconsistent routed expert dimensions")
		}
		selected += len(e.Tokens)
		padded += (len(e.Tokens) + 31) / 32 * 32
	}
	if selected != n*topK {
		return nil, false, fmt.Errorf("metal: got %d routed rows, want %d", selected, n*topK)
	}
	if active > math.MaxInt32/bytesPerExpert || padded == 0 || padded > math.MaxInt32/max(dim, hidden) {
		return nil, false, nil
	}

	rows := make([]int32, padded)
	tiles := make([]int32, padded/32)
	mapping := make([]int32, n*topK)
	coeff := make([]float32, n*topK)
	counts := make([]int, n)
	offset, packedExpert := 0, 0
	for i, e := range experts {
		if len(e.Tokens) == 0 {
			continue
		}
		prev := -1
		for j, route := range e.Tokens {
			t := route.Row
			if t <= prev || t >= n || counts[t] == topK {
				return nil, false, fmt.Errorf("metal: invalid routing for expert %d, token %d", i, t)
			}
			prev = t
			if j%32 == 0 {
				tiles[offset/32] = int32(packedExpert)
			}
			slot := t*topK + counts[t]
			rows[offset], mapping[slot], coeff[slot] = int32(t), int32(offset), route.Weight
			offset++
			counts[t]++
		}
		for offset%32 != 0 {
			rows[offset] = -1
			offset++
		}
		packedExpert++
	}
	for i, count := range counts {
		if count != topK {
			return nil, false, fmt.Errorf("metal: token %d has %d routed experts, want %d", i, count, topK)
		}
	}

	bank := active * bytesPerExpert
	maxBuffer := max(3*bank, 4*padded*max(dim, hidden), 4*n*dim, 4*n*topK)
	workingSet := 3*bank + 4*(2*n*dim+2*n*topK+padded+padded/32+2*padded*hidden+padded*dim)
	handle := C.mtl_expert_weights_new(C.size_t(3*bank), C.size_t(maxBuffer), C.size_t(workingSet))
	if handle == nil {
		return nil, false, nil
	}
	defer C.mtl_devbuf_free(handle)
	packedExpert = 0
	for _, e := range experts {
		if len(e.Tokens) == 0 {
			continue
		}
		for part, weights := range [...][]byte{e.Gate, e.Up, e.Down} {
			C.mtl_expert_weights_set(handle, C.size_t(part*bank+packedExpert*bytesPerExpert), unsafe.Pointer(&weights[0]), C.size_t(bytesPerExpert))
		}
		packedExpert++
	}
	input := x.Contiguous().Storage().F32()
	out := tensor.NewOn(device{}, tensor.F32, tensor.Shape{n, dim})
	rc := C.mtl_experts_q4k(handle, C.size_t(bank), (*C.float)(&input[0]), (*C.int32_t)(&rows[0]), (*C.int32_t)(&tiles[0]),
		(*C.int32_t)(&mapping[0]), (*C.float)(&coeff[0]), (*C.float)(&out.Storage().F32()[0]), C.int(n), C.int(padded), C.int(dim), C.int(hidden), C.int(topK))
	if rc == 1 {
		return nil, false, nil
	}
	if rc != 0 {
		return nil, true, fmt.Errorf("metal: grouped Q4_K experts failed (%d)", int(rc))
	}
	return out, true, nil
}
