//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

type expertPages struct {
	data   []byte
	offset int
}

// RoutedMappedQ4KSwiGLU evaluates GGUF-backed SwiGLU experts without copying
// their weights. The tensor names are ordered gate, up, down. Routes are
// indexed by the expert index in those tensors. Keep model open until return.
// When the file pages or geometry cannot be shared, used is false.
func (Backend) RoutedMappedQ4KSwiGLU(x *tensor.Tensor, model *gguf.RawFileHandle, names [3]string, routes [][]backend.ExpertToken, topK int) (*tensor.Tensor, bool, error) {
	if model == nil || model.RawFile == nil || x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 || topK < 1 || topK > len(routes) || len(routes) > math.MaxInt32 {
		return nil, false, nil
	}
	// Mapped weights avoid packing the active expert banks on every call.
	// On M2 Pro that pays off from 32 input rows, including partial tiles.
	if n := x.Shape()[0]; n < 32 || (n < 64 && DeviceName() != "Apple M2 Pro") {
		return nil, false, nil
	}
	var views [3]expertPages
	var banks [3][]byte
	dim := x.Shape()[1]
	gate := model.Tensors[names[0]]
	if len(gate.Shape) != 3 || dim <= 0 || gate.Shape[1] <= 0 || dim > math.MaxInt32/gate.Shape[1] || dim%256 != 0 || gate.Shape[1]%256 != 0 {
		return nil, false, nil
	}
	hidden := gate.Shape[1]
	stride := dim * hidden / 256 * 144
	for i, name := range names {
		w, ok := model.Tensors[name]
		if !ok || w.GGType != uint32(gguf.Q4_K) {
			return nil, false, nil
		}
		rows, cols := hidden, dim
		if i == 2 {
			rows, cols = cols, rows
		}
		if !slices.Equal(w.Shape, []int{len(routes), rows, cols}) || len(w.Data)%stride != 0 || len(w.Data)/stride != len(routes) {
			return nil, false, fmt.Errorf("metal: inconsistent mapped expert tensor %q", name)
		}
		pages, offset, ok := model.MappedTensorPages(name)
		if !ok {
			return nil, false, nil
		}
		views[i] = expertPages{pages, offset}
		banks[i] = w.Data
	}
	experts := make([]backend.Q4KExpert, len(routes))
	for i, rows := range routes {
		start, end := i*stride, (i+1)*stride
		experts[i] = backend.Q4KExpert{Gate: banks[0][start:end], Up: banks[1][start:end], Down: banks[2][start:end], Tokens: rows}
	}
	out, used, err := routedQ4KSwiGLU(x, experts, hidden, topK, &views)
	runtime.KeepAlive(model)
	return out, used, err
}

// RoutedQ4KSwiGLU evaluates routed expert projections together on Metal.
// Each expert receives only its selected rows. The result is in input order.
func (Backend) RoutedQ4KSwiGLU(x *tensor.Tensor, experts []backend.Q4KExpert, hidden, topK int) (*tensor.Tensor, bool, error) {
	return routedQ4KSwiGLU(x, experts, hidden, topK, nil)
}

func routedQ4KSwiGLU(x *tensor.Tensor, experts []backend.Q4KExpert, hidden, topK int, views *[3]expertPages) (*tensor.Tensor, bool, error) {
	if x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 || topK < 1 || topK > len(experts) {
		return nil, false, nil
	}
	n, dim := x.Shape()[0], x.Shape()[1]
	if (views == nil && n < 64) || hidden <= 0 || dim <= 0 || hidden%256 != 0 || dim%256 != 0 ||
		dim > math.MaxInt32/hidden || n > math.MaxInt32/max(dim, topK) || !Available() {
		return nil, false, nil
	}
	// The encoding is 144 bytes per 256 weights. Both dimensions are
	// block aligned, so transposing the down projection preserves its size.
	bytesPerExpert := (dim * hidden / 256) * 144
	active, tileCount, selected := 0, 0, 0
	for _, e := range experts {
		if len(e.Tokens) == 0 {
			continue
		}
		active++
		if len(e.Gate) != bytesPerExpert || len(e.Up) != bytesPerExpert || len(e.Down) != bytesPerExpert || len(e.Tokens) > n {
			return nil, false, fmt.Errorf("metal: inconsistent routed expert dimensions")
		}
		selected += len(e.Tokens)
		tileCount += (len(e.Tokens) + 31) / 32
	}
	if selected != n*topK {
		return nil, false, fmt.Errorf("metal: got %d routed rows, want %d", selected, n*topK)
	}
	if (views == nil && active > math.MaxInt32/bytesPerExpert) || selected == 0 || selected > math.MaxInt32/max(dim, hidden) {
		return nil, false, nil
	}

	rows := make([]int32, selected)
	tiles := make([]int32, 0, tileCount*3)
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
				bankIndex := packedExpert
				if views != nil {
					bankIndex = i
				}
				tiles = append(tiles, int32(bankIndex), int32(offset), int32(min(32, len(e.Tokens)-j)))
			}
			slot := t*topK + counts[t]
			rows[offset], mapping[slot], coeff[slot] = int32(t), int32(offset), route.Weight
			offset++
			counts[t]++
		}

		packedExpert++
	}
	for i, count := range counts {
		if count != topK {
			return nil, false, fmt.Errorf("metal: token %d has %d routed experts, want %d", i, count, topK)
		}
	}

	bank := active * bytesPerExpert
	maxBuffer := 4 * max(selected*max(dim, hidden), n*dim, n*topK)
	workingSet := 4 * (n*dim + 2*n*topK + selected + len(tiles) + selected*hidden + selected*dim)
	var handles [3]unsafe.Pointer
	var offsets [3]C.size_t
	if views != nil {
		for _, v := range views {
			workingSet += len(v.data)
			maxBuffer = max(maxBuffer, len(v.data))
		}
		if C.mtl_expert_weights_supported(C.size_t(maxBuffer), C.size_t(workingSet)) == 0 {
			return nil, false, nil
		}
		for i, v := range views {
			handles[i] = C.mtl_expert_weights_map(unsafe.Pointer(&v.data[0]), C.size_t(len(v.data)))
			if handles[i] == nil {
				return nil, false, nil
			}
			defer C.mtl_devbuf_free(handles[i])
			offsets[i] = C.size_t(v.offset)
		}
	} else {
		workingSet += 3 * bank
		handle := C.mtl_expert_weights_new(C.size_t(3*bank), C.size_t(max(maxBuffer, 3*bank)), C.size_t(workingSet))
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
		for i := range handles {
			handles[i] = handle
			offsets[i] = C.size_t(i * bank)
		}
	}
	if !x.IsContiguous() {
		x = x.Contiguous()
	}
	input := x.Storage().F32()[x.Offset():][:n*dim]
	out := tensor.NewOn(device{}, tensor.F32, tensor.Shape{n, dim})
	rc := C.mtl_experts_q4k(handles[0], offsets[0], handles[1], offsets[1], handles[2], offsets[2], (*C.float)(&input[0]), (*C.int32_t)(&rows[0]), (*C.int32_t)(&tiles[0]),
		(*C.int32_t)(&mapping[0]), (*C.float)(&coeff[0]), (*C.float)(&out.Storage().F32()[0]), C.int(n), C.int(tileCount), C.int(dim), C.int(hidden), C.int(topK), C.size_t(workingSet))
	if rc == 1 {
		return nil, false, nil
	}
	if rc != 0 {
		return nil, true, fmt.Errorf("metal: grouped Q4_K experts failed (%d)", int(rc))
	}
	return out, true, nil
}
