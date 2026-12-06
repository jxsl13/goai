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
	"sync"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type vitInferenceSession struct {
	mu     sync.Mutex
	handle C.uintptr_t
	attrs  backend.ViTLossAndGradAttrs
}

// NewViTInferenceSessionF32 captures a fixed model in resident Metal buffers.
func (Backend) NewViTInferenceSessionF32(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) (backend.ViTInferenceSession, bool, error) {
	if len(in) < 2 || in[1] != nil || !vitMetalGraphGeometry(in, attrs) {
		return nil, false, nil
	}
	if attrs.Batch > math.MaxInt32/attrs.Patches || attrs.Classes > math.MaxInt32 {
		return nil, false, nil
	}
	inputPtrs := make([]C.uintptr_t, len(in))
	var pins runtime.Pinner
	defer pins.Unpin()
	for i, value := range in {
		if i < 2 {
			continue
		}
		data := &value.Storage().F32()[0]
		pins.Pin(data)
		inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
	}
	var status C.int
	handle := C.mtl_vit_inference_session_new(&inputPtrs[0],
		C.int(attrs.Depth), C.int(attrs.Batch), C.int(attrs.Patches), C.int(attrs.PatchDim),
		C.int(attrs.Dim), C.int(attrs.Hidden), C.int(attrs.Heads), C.int(attrs.Classes),
		C.float(attrs.Eps1), C.float(attrs.Eps2), C.float(attrs.FinalEps), &status)
	if handle == 0 {
		return nil, true, fmt.Errorf("metal: create ViT inference session (code %d)", int(status))
	}
	return &vitInferenceSession{handle: handle, attrs: attrs}, true, nil
}

func (s *vitInferenceSession) Forward(patches *tensor.Tensor) (*tensor.Tensor, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle == 0 {
		return nil, fmt.Errorf("metal: ViT inference session is closed")
	}
	a := s.attrs
	if patches == nil || patches.Dtype() != tensor.F32 || !patches.IsContiguous() ||
		patches.Offset() != 0 || !vitMetalShape2(patches, a.Batch*a.Patches, a.PatchDim) {
		return nil, fmt.Errorf("metal: ViT inference needs contiguous F32 patches [%d,%d]", a.Batch*a.Patches, a.PatchDim)
	}
	out := tensor.New(tensor.F32, tensor.Shape{a.Batch, a.Classes})
	rc := C.mtl_vit_inference_session_forward(s.handle,
		(*C.float)(&patches.Storage().F32()[0]), (*C.float)(&out.Storage().F32()[0]))
	if rc != 0 {
		return nil, fmt.Errorf("metal: ViT inference session forward failed (code %d)", int(rc))
	}
	return out, nil
}

func (s *vitInferenceSession) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.handle != 0 {
		C.mtl_vit_inference_session_close(s.handle)
		s.handle = 0
	}
	return nil
}
