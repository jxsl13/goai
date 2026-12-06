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
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

const cnnGraphMaxDepth = 8

type cnnGraphGeometry struct {
	channels [cnnGraphMaxDepth + 1]C.int
	kernels  [cnnGraphMaxDepth]C.int
	depth    int
	batch    int
	side     int
	classes  int
}

// CNNGraphHostBackend prefers CPU execution for small host-resident CNN
// workloads whose estimated compute fits below the Metal submission crossover.
func (Backend) CNNGraphHostBackend(in []*tensor.Tensor) backend.Backend {
	if runtime.GOARCH != "arm64" || len(in) < 6 || len(in) > 4+2*cnnGraphMaxDepth ||
		len(in)%2 != 0 || in[0] == nil || in[0].Ndim() != 4 {
		return nil
	}
	training := in[1] != nil
	pixelLimit, work := 2048, 1<<20
	if training {
		pixelLimit, work = 1024, 1<<19
	}
	shape := in[0].Shape()
	batch, side := shape[0], shape[2]
	stages := (len(in) - 4) / 2
	if batch <= 0 || side <= 0 || side != shape[3] || side%(1<<stages) != 0 ||
		batch > pixelLimit/side/side {
		return nil
	}
	pixels := batch * side * side
	for i := 2; i < len(in)-2; i += 2 {
		w := in[i]
		if w == nil || w.Numel() > work/pixels {
			return nil
		}
		work -= w.Numel() * pixels
		pixels /= 4
	}
	head := in[len(in)-2]
	if head == nil || head.Numel() > work/batch {
		return nil
	}
	for _, t := range in {
		if t != nil && t.Device().Kind() != tensor.KindCPU {
			return nil
		}
	}
	if _, ok := cnnMetalGeometry(in); !ok {
		return nil
	}
	cpu, ok := cpuPrefers(backend.OpConv2D, tensor.F32)
	if !ok {
		return nil
	}
	if training {
		if _, ok := cpu.Kernel(backend.OpConv2DBackward, tensor.F32); !ok {
			return nil
		}
	}
	return cpu
}

// CNNGraphF32 runs the vision CNN on a single Metal graph. Inputs are images,
// targets (nil for inference), and alternating weights and biases for the
// convolution stages and classification head. With targets, the graph returns
// mean cross-entropy followed by gradients in parameter order.
func (Backend) CNNGraphF32(in []*tensor.Tensor) (out []*tensor.Tensor, supported bool, err error) {
	geometry, ok := cnnMetalGeometry(in)
	if !ok {
		return nil, false, nil
	}
	var train C.int
	if in[1] != nil {
		train = 1
		out = make([]*tensor.Tensor, len(in)-1)
		out[0] = tensor.New(tensor.F32, tensor.Shape{})
		for i, param := range in[2:] {
			//perfscan:ignore PS2001 the caller owns one output buffer per gradient
			out[i+1] = tensor.New(tensor.F32, param.Shape())
		}
	} else {
		out = []*tensor.Tensor{tensor.New(tensor.F32, tensor.Shape{geometry.batch, geometry.classes})}
	}
	var inputPtrs, outputPtrs [4 + 2*cnnGraphMaxDepth]C.uintptr_t
	var outputBytes [4 + 2*cnnGraphMaxDepth]C.size_t
	var pins runtime.Pinner
	defer pins.Unpin()
	for i, value := range in {
		if value != nil {
			data := &value.Storage().F32()[value.Offset()]
			pins.Pin(data)
			inputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
		}
	}
	for i, value := range out {
		data := &value.Storage().F32()[0]
		pins.Pin(data)
		outputPtrs[i] = C.uintptr_t(uintptr(unsafe.Pointer(data)))
		outputBytes[i] = C.size_t(value.Numel()) * C.size_t(unsafe.Sizeof(float32(0)))
	}
	rc := C.mtl_cnn_graph_f32(&inputPtrs[0], &outputPtrs[0], &outputBytes[0], &geometry.channels[0], &geometry.kernels[0],
		C.int(geometry.depth), C.int(geometry.batch), C.int(geometry.side), C.int(geometry.classes), train)
	if rc != 0 {
		return nil, true, fmt.Errorf("metal: CNN graph failed (code %d)", int(rc))
	}
	for _, value := range out {
		if !(cnnMaxAbs(value) <= math.MaxFloat32) {
			return nil, false, nil
		}
	}
	return out, true, nil
}

func cnnMetalGeometry(in []*tensor.Tensor) (cnnGraphGeometry, bool) {
	var g cnnGraphGeometry
	if len(in) < 6 || len(in) > 4+2*cnnGraphMaxDepth || len(in)%2 != 0 {
		return g, false
	}
	for i, value := range in {
		if i == 1 && value == nil {
			continue
		}
		if value == nil || value.Dtype() != tensor.F32 || !value.IsContiguous() ||
			value.Numel() == 0 || value.Numel() > 1<<24 {
			return g, false
		}
	}
	image := in[0].Shape()
	if len(image) != 4 || image[2] != image[3] {
		return g, false
	}
	g.depth = (len(in) - 4) / 2
	g.batch, g.side = image[0], image[2]
	if g.side%(1<<g.depth) != 0 {
		return g, false
	}
	g.channels[0] = C.int(image[1])
	// Keep every convolution and reduction below the F32 overflow range.
	// An upper bound also rejects NaNs and infinities before graph execution.
	bound := cnnMaxAbs(in[0])
	side := g.side
	for i := range g.depth {
		w, b := in[2+2*i], in[3+2*i]
		shape := w.Shape()
		if len(shape) != 4 || shape[1] != int(g.channels[i]) || shape[2] != shape[3] ||
			shape[2]%2 != 1 || !b.Shape().Equal(tensor.Shape{shape[0]}) ||
			int64(g.batch)*int64(side)*int64(side)*int64(shape[0]) > 1<<24 {
			return g, false
		}
		bound = bound*cnnMaxAbs(w)*float64(w.Numel()/shape[0]) + cnnMaxAbs(b)
		if !(bound <= math.MaxFloat32) {
			return g, false
		}
		g.channels[i+1], g.kernels[i] = C.int(shape[0]), C.int(shape[2])
		side /= 2
	}
	w, b := in[len(in)-2], in[len(in)-1]
	shape := w.Shape()
	if len(shape) != 2 || shape[0] != int(g.channels[g.depth]) || !b.Shape().Equal(tensor.Shape{shape[1]}) ||
		int64(g.batch)*int64(shape[1]) > 1<<24 {
		return g, false
	}
	bound = max(bound*float64(side*side), bound*cnnMaxAbs(w)*float64(shape[0])+cnnMaxAbs(b))
	if !(bound <= math.MaxFloat32/2) {
		return g, false
	}
	g.classes = shape[1]
	if targets := in[1]; targets != nil {
		if !targets.Shape().Equal(tensor.Shape{g.batch}) {
			return g, false
		}
		for _, label := range cnnTensorData(targets) {
			if !(label >= 0 && label < float32(g.classes) && label == float32(int(label))) {
				return g, false
			}
		}
	}
	return g, true
}

func cnnTensorData(t *tensor.Tensor) []float32 {
	return t.Storage().F32()[t.Offset() : t.Offset()+t.Numel()]
}

func cnnMaxAbs(t *tensor.Tensor) float64 {
	return float64(math.Float32frombits(cnnAbsBits(cnnTensorData(t))))
}

func cnnAbsBits(data []float32) uint32 {
	// Keep small parameter groups in Go. For larger tensors, the vector
	// reduction amortizes the cgo call.
	if len(data) >= 4096 {
		return uint32(C.mtl_cnn_abs_bits((*C.float)(&data[0]), C.size_t(len(data))))
	}
	return cnnScalarAbsBits(data)
}

func cnnScalarAbsBits(data []float32) uint32 {
	var largest uint32
	for _, v := range data {
		// Unsigned absolute F32 bits are ordered by magnitude, with Inf and
		// NaN above all finite values.
		largest = max(largest, math.Float32bits(v)&0x7fffffff)
	}
	return largest
}
