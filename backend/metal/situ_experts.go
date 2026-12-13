//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

type residentSiTUExperts struct {
	gateUp, down  *ResidentQWeight
	parameters    *DeviceBuffer
	model         *gguf.RawFileHandle
	width, hidden int
	expertCount   int
}

func (bank *residentSiTUExperts) Close() error {
	if bank.gateUp != nil {
		bank.gateUp.Close()
	}
	if bank.down != nil {
		bank.down.Close()
	}
	if bank.parameters != nil {
		bank.parameters.Release()
	}
	bank.model = nil
	return nil
}

// MapDecodeSiTUExperts maps compressed gate-up and down banks and uploads their
// optional float32 selection bias, gate-up scale and down scale in that order.
// Keep model open until the banks and all work referencing them are released.
func (dev Backend) MapDecodeSiTUExperts(model *gguf.RawFileHandle, names [5]string) (gpudecode.Weight, error) {
	if model == nil || model.RawFile == nil {
		return nil, fmt.Errorf("metal: missing SiTU expert model")
	}
	gateUp, down := model.Tensors[names[0]], model.Tensors[names[1]]
	if len(gateUp.Shape) != 3 || len(down.Shape) != 3 {
		return nil, fmt.Errorf("metal: SiTU expert banks require rank-three weights")
	}
	if (gateUp.GGType != qtNVFP4 && gateUp.GGType != qtQ5_K) || (down.GGType != qtNVFP4 && down.GGType != qtQ8_0) {
		return nil, fmt.Errorf("metal: unsupported SiTU expert formats %d and %d", gateUp.GGType, down.GGType)
	}
	experts, fused, width := gateUp.Shape[0], gateUp.Shape[1], gateUp.Shape[2]
	hidden := fused / 2
	if experts < 1 || experts > 256 || fused < 2 || fused%2 != 0 || width < 1 ||
		fused > math.MaxInt32/experts || width > math.MaxInt32/experts || !slices.Equal(down.Shape, tensor.Shape{experts, width, hidden}) {
		return nil, fmt.Errorf("metal: invalid SiTU expert banks %v and %v", gateUp.Shape, down.Shape)
	}
	bank := &residentSiTUExperts{width: width, hidden: hidden, expertCount: experts, model: model}
	for _, field := range []struct {
		name       string
		q          gguf.QuantTensor
		rows, cols int
		dst        **ResidentQWeight
	}{
		{names[0], gateUp, experts * fused, width, &bank.gateUp}, {names[1], down, experts * width, hidden, &bank.down},
	} {
		rowBytes, _, ok := residentRowBytes(field.q.GGType, field.cols)
		if !ok || len(field.q.Data)%field.rows != 0 || len(field.q.Data)/field.rows != rowBytes {
			bank.Close()
			return nil, fmt.Errorf("metal: invalid SiTU expert bytes for %s", field.name)
		}
		pages, offset, _ := model.MappedTensorPages(field.name)
		mapped, err := dev.MapQuant(pages, offset, field.q.GGType, field.rows, field.cols)
		if errors.Is(err, backend.ErrQuantUnsupported) {
			mapped, err = uploadResident(field.q.Data, field.q.GGType, field.rows, field.cols)
		}
		if err != nil {
			bank.Close()
			return nil, err
		}
		*field.dst = mapped.(*ResidentQWeight)
	}
	params := make([]float32, 3*experts)
	for i := range experts {
		params[3*i+1], params[3*i+2] = 1, 1
	}
	for column, name := range names[2:] {
		q, ok := model.Tensors[name]
		if name == "" || !ok {
			continue
		}
		if q.GGType != qtF32 || !slices.Equal(q.Shape, tensor.Shape{experts}) || len(q.Data) != 4*experts {
			bank.Close()
			return nil, fmt.Errorf("metal: %s must have %d float32 expert values", name, experts)
		}
		v, err := q.Dequantize()
		if err != nil {
			bank.Close()
			return nil, err
		}
		for i, x := range v.Storage().F32() {
			if !finiteSiTU(x) {
				bank.Close()
				return nil, fmt.Errorf("metal: %s expert %d is not finite", name, i)
			}
			params[3*i+column] = x
		}
	}
	buf, err := NewDeviceBufferF32(params)
	if err != nil {
		bank.Close()
		return nil, err
	}
	bank.parameters = buf
	return bank, nil
}

func finiteSiTU(x float32) bool { return x >= -math.MaxFloat32 && x <= math.MaxFloat32 }

// SiTUExperts writes selected and weighted SiTU expert outputs. Router logits,
// activations and output are device-resident float32 matrices.
func (m decodeRecorder) SiTUExperts(x, logits, dst gpudecode.Buffer, weights gpudecode.Weight, rows, topK int, scale, beta, linearBeta float32) error {
	w, ok := weights.(*residentSiTUExperts)
	xb, xOK := x.(*DeviceBuffer)
	lb, lOK := logits.(*DeviceBuffer)
	ob, oOK := dst.(*DeviceBuffer)
	if !ok || w == nil || w.gateUp == nil || w.gateUp.handle == nil || w.down == nil || w.down.handle == nil || w.parameters == nil ||
		m.r == nil || m.r.handle == nil || !xOK || !lOK || !oOK || xb == nil || lb == nil || ob == nil ||
		xb.handle == nil || lb.handle == nil || ob.handle == nil || xb.bytes != 4 || lb.bytes != 4 || ob.bytes != 4 ||
		rows < 1 || topK < 1 || topK > w.expertCount || rows > math.MaxInt32/topK/max(w.width, w.hidden) ||
		rows > xb.n/w.width || rows > lb.n/w.expertCount || rows > ob.n/w.width ||
		!finiteSiTU(scale) || !finiteSiTU(beta) || beta <= 0 || !finiteSiTU(linearBeta) || linearBeta <= 0 {
		return fmt.Errorf("metal: invalid SiTU expert geometry or buffers")
	}
	rc := C.mtl_recorder_situ_experts(m.r.handle, xb.handle, lb.handle, ob.handle,
		w.gateUp.handle, w.gateUp.offset, w.down.handle, w.down.offset, w.parameters.handle,
		C.int(rows), C.int(w.width), C.int(w.hidden), C.int(w.expertCount), C.int(topK),
		C.int(w.gateUp.qt), C.int(w.down.qt), C.float(scale), C.float(beta), C.float(linearBeta), m.r.takeBarrier())
	runtime.KeepAlive(w)
	runtime.KeepAlive([...]gpudecode.Buffer{x, logits, dst})
	if rc != 0 {
		return fmt.Errorf("metal: SiTU experts failed (%d)", int(rc))
	}
	return nil
}
